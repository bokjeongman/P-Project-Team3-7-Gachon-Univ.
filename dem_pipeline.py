"""DEM segmentation training and whole-raster inference (temporary data contract)."""
from pathlib import Path
import json
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp

CLASSES = ('정상', '단차', '돌출·함몰', '보간 오류', '형상 왜곡')
IGNORE = 255
PATCH = 64
STRIDE = 32


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_stats(path):
    with open(path, encoding='utf-8') as f:
        stats = json.load(f)
    if stats.get('patch_mean_subtracted') is True:
        if stats.get('patch') != PATCH or stats.get('stride') != STRIDE or stats.get('ignore_input_value') != 0.0:
            raise ValueError('전처리 패치 크기, 간격 또는 무시 픽셀 값이 맞지 않습니다.')
        # The preprocessing code subtracts the patch mean, then divides by std only.
        mean, std = 0.0, float(stats['std'])
    elif stats.get('schema') == 'dem-relative-v1':
        mean, std = float(stats['mean']), float(stats['std'])
    else:
        raise ValueError('지원하지 않는 정규화 통계 형식입니다.')
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError('정규화 mean과 std는 유한해야 하며 std는 양수여야 합니다.')
    return {'schema': 'dem-relative-v1', 'mean': mean, 'std': std}


class Patches(Dataset):
    def __init__(self, dem, label, augment=False):
        if dem.dtype != np.float32 or dem.ndim != 4 or dem.shape[1:] != (1, PATCH, PATCH):
            raise ValueError('dem은 float32 (N,1,64,64)여야 합니다.')
        if label.dtype != np.uint8 or label.shape != (len(dem), PATCH, PATCH):
            raise ValueError('label은 uint8 (N,64,64)여야 합니다.')
        if len(dem) < 1 or not np.isfinite(dem).all():
            raise ValueError('데이터가 비었거나 dem에 NaN/Inf가 있습니다.')
        if not np.isin(label, [0, 1, 2, 3, 4, IGNORE]).all():
            raise ValueError('지원하지 않는 라벨이 있습니다.')
        if ((label != IGNORE).sum(axis=(1, 2)) == 0).any():
            raise ValueError('모든 픽셀이 무시된 패치가 있습니다.')
        if np.any(dem[:, 0][label == IGNORE] != 0):
            raise ValueError('임시 계약에 따라 무시 픽셀의 정규화된 입력값은 0이어야 합니다.')
        self.x, self.y, self.augment = dem, label, augment

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        x, y = self.x[index], self.y[index]
        if self.augment:
            k = np.random.randint(4)
            x, y = np.rot90(x, k, axes=(-2, -1)), np.rot90(y, k)
            if np.random.rand() < 0.5:
                x, y = np.flip(x, -1), np.flip(y, -1)
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy()).long()


def load_patches(path, augment=False):
    with np.load(path, allow_pickle=False) as data:
        if not {'dem', 'label', 'meta'} <= set(data.files):
            raise ValueError(f'{path}: dem, label, meta가 필요합니다.')
        # meta is deliberately left untouched, possibly object-typed; not used in training.
        return Patches(data['dem'], data['label'], augment)


def dummy_patches(count, seed, augment=False):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(count, 1, PATCH, PATCH)).astype(np.float32)
    y = rng.integers(0, 5, size=(count, PATCH, PATCH), dtype=np.uint8)
    y[:, :4, :] = IGNORE
    x[:, 0, :4, :] = 0
    return Patches(x, y, augment)


def build_model(name, pretrained=False):
    weights = 'imagenet' if pretrained else None
    args = dict(in_channels=1, classes=5, activation=None, encoder_weights=weights)
    if name == 'unet':
        return smp.Unet(encoder_name='resnet34', **args)
    if name == 'deeplabv3plus':
        return smp.DeepLabV3Plus(encoder_name='resnet34', **args)
    if name == 'segformer':
        return smp.Segformer(encoder_name='mit_b0', **args)
    raise ValueError(f'알 수 없는 모델: {name}')


def loss_fn(logits, target):
    # CE supplies gradients for absent classes; Dice emphasizes overlap for rare labels.
    ce = F.cross_entropy(logits, target, ignore_index=IGNORE)
    valid = target != IGNORE
    labels = target.masked_fill(~valid, 0)
    truth = F.one_hot(labels, 5).permute(0, 3, 1, 2).to(logits.dtype)
    truth = truth * valid.unsqueeze(1)
    probs = logits.softmax(1) * valid.unsqueeze(1)
    intersection = (probs * truth).sum((0, 2, 3))
    denom = probs.sum((0, 2, 3)) + truth.sum((0, 2, 3))
    present = truth.sum((0, 2, 3)) > 0
    dice = 1 - ((2 * intersection[present] + 1e-6) / (denom[present] + 1e-6)).mean()
    return ce + dice


def epoch_step(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = pixels = 0
    confusion = torch.zeros((5, 5), dtype=torch.int64, device=device)
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            if logits.shape != (len(x), 5, PATCH, PATCH):
                raise ValueError(f'출력 크기 오류: {logits.shape}')
            loss = loss_fn(logits, y)
            if not torch.isfinite(loss):
                raise ValueError('손실이 유한하지 않습니다.')
            if training:
                loss.backward()
                optimizer.step()
            valid = y != IGNORE
            count = int(valid.sum().item())
            loss_sum += loss.item() * count
            pixels += count
            pred = logits.argmax(1)
            confusion += torch.bincount((5 * y[valid] + pred[valid]), minlength=25).reshape(5, 5)
    c = confusion.cpu().numpy()
    tp = int(c[1:, 1:].sum())
    fp, fn = int(c[0, 1:].sum()), int(c[1:, 0].sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {'loss': loss_sum / pixels, 'binary_f1': f1}


def train_model(name, train_data, val_data, stats, out_dir, seed=42, epochs=1,
                batch_size=2, lr=1e-4, pretrained=False, smoke=True):
    if batch_size < 2 or len(train_data) < 2 or epochs < 1:
        raise ValueError('batch_size 및 학습 패치는 최소 2, epochs는 최소 1이어야 합니다.')
    seed_all(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                              drop_last=(len(train_data) % batch_size == 1), generator=gen)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    model = build_model(name, pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = 'SMOKE_NOT_FOR_USE' if smoke else 'real'
    path = out_dir / f'{name}_seed{seed}_{mode}.pt'
    best_loss = float('inf')
    history = []
    for epoch in range(1, epochs + 1):
        train_metrics = epoch_step(model, train_loader, device, opt)
        val_metrics = epoch_step(model, val_loader, device)
        history.append({'epoch': epoch, 'train': train_metrics, 'validation': val_metrics})
        print(f'{name} epoch {epoch}: train loss={train_metrics["loss"]:.4f}, '
              f'val loss={val_metrics["loss"]:.4f}, patch binary F1={val_metrics["binary_f1"]}')
        if val_metrics['loss'] < best_loss:
            best_loss = val_metrics['loss']
            torch.save({'version': 1, 'model_name': name, 'state_dict': model.state_dict(),
                        'optimizer': opt.state_dict(), 'epoch': epoch, 'seed': seed,
                        'stats': stats, 'patch_size': PATCH, 'stride': STRIDE,
                        'classes': list(CLASSES), 'smoke': smoke, 'pretrained': pretrained,
                        'learning_rate': lr, 'batch_size': batch_size,
                        'validation_loss': best_loss}, path)
    with open(path.with_suffix('.json'), 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    del model, opt
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return path


def window_positions(length, patch=PATCH, stride=STRIDE):
    if length <= patch:
        return [0]
    positions = list(range(0, length - patch + 1, stride))
    if positions[-1] != length - patch:
        positions.append(length - patch)
    return positions


def normalize_patch(values, valid, stats):
    result = np.zeros((PATCH, PATCH), dtype=np.float32)
    if valid.any():
        relative = values[valid].astype(np.float32) - values[valid].mean(dtype=np.float64)
        result[valid] = (relative - stats['mean']) / stats['std']
    return result


def dem_valid_mask(values, source_valid):
    """Apply the project sea/NoData convention to the supplied raster extent."""
    from scipy import ndimage
    finite = np.asarray(source_valid, dtype=bool) & np.isfinite(values)
    sea_seed = finite & (values <= 0)
    low = finite & (values <= 2)
    sea = ndimage.binary_propagation(sea_seed, structure=np.ones((3, 3)), mask=low)
    invalid = ~finite | sea
    land = ~invalid
    labels, count = ndimage.label(land, structure=np.ones((3, 3)))
    if count:
        sizes = np.bincount(labels.ravel())
        edge = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
        enclosed_small = sizes < 16
        enclosed_small[0] = False
        enclosed_small[edge] = False
        invalid |= enclosed_small[labels]
    return ~invalid


def infer_raster(input_path, checkpoint_path, output_path, allow_smoke=False):
    import rasterio
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint['smoke'] and not allow_smoke:
        raise ValueError('가짜 데이터 가중치는 실제 추론에 사용할 수 없습니다.')
    if checkpoint['patch_size'] != PATCH or checkpoint['stride'] != STRIDE:
        raise ValueError('체크포인트의 패치 설정이 현재 코드와 다릅니다.')
    model = build_model(checkpoint['model_name'], pretrained=False).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    with rasterio.open(input_path) as src:
        if src.count != 1 or src.crs is None:
            raise ValueError('좌표계가 있는 1밴드 DEM이 필요합니다.')
        if src.crs.to_epsg() != 5179 or not np.allclose(src.res, (90, 90)):
            raise ValueError('임시 입력 계약: EPSG:5179, 90m DEM만 지원합니다.')
        elevation = src.read(1, masked=True).astype(np.float32)
        h, w = elevation.shape
        values = np.asarray(elevation.filled(np.nan), dtype=np.float32)
        valid = dem_valid_mask(values, ~np.ma.getmaskarray(elevation))
        prob_sum = np.zeros((5, h, w), dtype=np.float32)
        coverage = np.zeros((h, w), dtype=np.uint16)
        with torch.no_grad():
            for row in window_positions(h):
                for col in window_positions(w):
                    hh, ww = min(PATCH, h-row), min(PATCH, w-col)
                    patch = np.zeros((PATCH, PATCH), dtype=np.float32)
                    mask = np.zeros((PATCH, PATCH), dtype=bool)
                    patch[:hh, :ww] = values[row:row+hh, col:col+ww]
                    mask[:hh, :ww] = valid[row:row+hh, col:col+ww]
                    if not mask.any():
                        continue
                    x = normalize_patch(patch, mask, checkpoint['stats'])
                    logits = model(torch.from_numpy(x[None, None]).to(device))
                    probabilities = logits.softmax(1)[0, :, :hh, :ww].cpu().numpy()
                    prob_sum[:, row:row+hh, col:col+ww] += probabilities
                    coverage[row:row+hh, col:col+ww] += 1
        if np.any(valid & (coverage == 0)):
            raise RuntimeError('일부 유효 픽셀을 추론하지 못했습니다.')
        prediction = np.full((h, w), IGNORE, dtype=np.uint8)
        score = np.full((h, w), np.nan, dtype=np.float32)
        if valid.any():
            probs = prob_sum[:, valid] / coverage[valid]
            prediction[valid] = probs.argmax(axis=0).astype(np.uint8)
            score[valid] = 1 - probs[0]
        profile = src.profile.copy()
        profile.update(driver='GTiff', count=1, dtype='uint8', nodata=IGNORE, compress='lzw')
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(prediction, 1)
        score_path = output_path.with_name(output_path.stem + '_anomaly_score.tif')
        profile.update(dtype='float32', nodata=np.nan)
        with rasterio.open(score_path, 'w', **profile) as dst:
            dst.write(score, 1)
    return prediction, score, output_path, score_path
