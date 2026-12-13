"""Aşama 1 Colab notebook'unu üretir: Segmentation_Multi_Model.ipynb"""
import json, os

cells = []
md = lambda s: cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n')})
code = lambda s: cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.strip('\n')})

md(r"""
# Aşama 1 · Kapalı yol tespiti: 7 segmentasyon modelinin karşılaştırılması (RescueNet)

UAV hasar segmentasyonu aşaması. Aynı veri, aynı veri artırımı, aynı kayıp ve aynı değerlendirmeyle **7 model** eğitilir:

| # | Model | Omurga | Ön eğitim | Kütüphane |
|---|---|---|---|---|
| 1 | **SegFormer-B4** (önerilen) | MiT-B4 (dönüştürücü) | ADE20K | Hugging Face |
| 2 | SegFormer-B2 | MiT-B2 | ADE20K | Hugging Face |
| 3 | UPerNet | ConvNeXt-Small | ADE20K | Hugging Face |
| 4 | DeepLabV3+ | ResNet-101 | ImageNet | segmentation-models-pytorch |
| 5 | PSPNet | ResNet-101 | ImageNet | segmentation-models-pytorch |
| 6 | U-Net (scSE dikkat) | ResNet-50 | ImageNet | segmentation-models-pytorch |
| 7 | FPN | ResNet-50 | ImageNet | segmentation-models-pytorch |

DeepLabV3+ ve PSPNet, RescueNet çalışmasındaki ResNet-101 omurgalı taban modellerdir; böylece literatürle aynı mimariler kendi protokolümüzle de ölçülür.

**Önceki çalışmadan (Yunanistan / ITS 2026) farklar:** SegFormer-B4 50 yerine **100 epoch**, farklı rastgele tohum (42), 6 karşılaştırma modeli, tüm modellerde ROC/PR eğrisi ve karışıklık matrisi.

**Nasıl çalıştırılır (Colab Pro):** Çalışma zamanı › Çalışma zamanı türünü değiştir › **A100 GPU** (yoksa L4). Hücreleri sırayla çalıştırın.
1. Önce `QUICK_TEST = True` ile her modelin birkaç adımlık denemesi (≈10 dk). Bu adım her modelin **epoch süresini ölçer** ve toplam süre/işlem birimi tahminini yazdırır.
2. Sonra `QUICK_TEST = False` yapıp eğitimi başlatın. Modeller sırayla eğitilir; her epoch sonunda Drive'a kayıt alınır.
3. **Bağlantı koparsa / işlem birimi biterse:** hücreleri baştan çalıştırın; biten modeller atlanır, yarım kalan model kaldığı epoch'tan devam eder. `RUN_ONLY` ile yalnızca bazı modelleri seçebilirsiniz (ör. iki ayrı Colab sekmesinde farklı modeller).

**Zaman kısıtlıysa iki sekmede paralel çalıştırın** (aynı Drive klasörüne yazarlar, birbirini bozmaz):
- **Sekme A (A100):** `RUN_ONLY = ['segformer_b4']` → yaklaşık 5–6 saat
- **Sekme B (A100 ya da L4):** `RUN_ONLY = ['segformer_b2', 'upernet_convnext', 'deeplabv3p_r101', 'pspnet_r101', 'unet_scse_r50', 'fpn_r50']`
- İkisi de bitince herhangi bir sekmede 9. ve 10. hücreleri çalıştırın (karşılaştırma tablosu ve şekiller).
- Hızlı deneme (`QUICK_TEST = True`) için `RUN_ONLY = None` bırakın; süre tahmini bütün modeller için yazdırılır.

Veri, Model 1'in Drive'daki önbelleğinden (`ResQRoad_model/rescuenet_1024.tar`) gelir; yoksa figshare'den indirilir.
""")

md("## 1. Kurulum, GPU ve Google Drive")
code(r"""
# [COLAB]
!pip -q install segmentation-models-pytorch timm
!nvidia-smi
from google.colab import drive
drive.mount('/content/drive')
""")

md("## 2. Ayarlar\nYalnızca bu hücreyi değiştirmeniz yeterli.")
code(r"""
import os, random, json, time, math, glob
import numpy as np, torch

WORK = '/content/drive/MyDrive/ResQRoad_model'          # Model 1'in Drive klasörü (veri önbelleği burada)
OUT_ROOT = f'{WORK}/segmentation_comparison'                # bu deneyin tüm çıktıları
DATA, ZIPS = '/content/rescuenet', '/content/zips'

QUICK_TEST = True            # True: her model ~40 adım + süre ölçümü. Sonra False.
RUN_ONLY = None              # None = hepsi; örnek: ['deeplabv3p_r101', 'pspnet_r101']

SEED = 42
EPOCHS_MAIN = 100            # önerilen model (SegFormer-B4)
EPOCHS_CMP = 25              # karşılaştırma modelleri (hepsi aynı bütçe; teslim tarihine göre)
LONG_SIDE, CROP, SCALE = 1024, 512, (0.5, 2.0)
WEIGHT_DECAY = 0.01
NUM_WORKERS = min(12, os.cpu_count() or 2)

GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
BIG = any(k in GPU for k in ('A100', 'H100'))
AMP_DTYPE = torch.bfloat16 if (BIG or 'L4' in GPU) else torch.float16
BATCH = 16 if BIG else 8

# ad: (kütüphane, mimari / HF adı, omurga, öğrenme oranı, epoch)
MODELS = {
    'segformer_b4':     ('hf_segformer', 'nvidia/segformer-b4-finetuned-ade-512-512', 'MiT-B4', 6e-5, EPOCHS_MAIN),
    'segformer_b2':     ('hf_segformer', 'nvidia/segformer-b2-finetuned-ade-512-512', 'MiT-B2', 6e-5, EPOCHS_CMP),
    'upernet_convnext': ('hf_upernet', 'openmmlab/upernet-convnext-small', 'ConvNeXt-S', 1e-4, EPOCHS_CMP),
    'deeplabv3p_r101':  ('smp', 'DeepLabV3Plus', 'resnet101', 2e-4, EPOCHS_CMP),
    'pspnet_r101':      ('smp', 'PSPNet', 'resnet101', 2e-4, EPOCHS_CMP),
    'unet_scse_r50':    ('smp', 'Unet', 'resnet50', 2e-4, EPOCHS_CMP),
    'fpn_r50':          ('smp', 'FPN', 'resnet50', 2e-4, EPOCHS_CMP),
}
NICE = {'segformer_b4': 'SegFormer-B4 (önerilen)', 'segformer_b2': 'SegFormer-B2', 'upernet_convnext': 'UPerNet + ConvNeXt-S',
        'deeplabv3p_r101': 'DeepLabV3+ (ResNet-101)', 'pspnet_r101': 'PSPNet (ResNet-101)',
        'unet_scse_r50': 'U-Net + scSE (ResNet-50)', 'fpn_r50': 'FPN (ResNet-50)'}

RARE_CLASSES, RARE_CROP_P, RARE_IMG_WEIGHT, COPY_PASTE_P = [8, 5], 0.5, 3.0, 0.3
OHEM_FRAC, DICE_W = 0.3, 0.5
CLASSES = ['background', 'water', 'building-no-damage', 'building-minor-damage', 'building-major-damage',
           'building-total-destruction', 'vehicle', 'road-clear', 'road-blocked', 'tree', 'pool']
CLASSES_TR = ['arka plan', 'su', 'hasarsız bina', 'az hasarlı bina', 'çok hasarlı bina', 'yıkılmış bina',
              'araç', 'açık yol', 'kapalı yol', 'ağaç', 'havuz']
NC = len(CLASSES)
PALETTE = np.array([[0, 0, 0], [61, 230, 250], [180, 120, 120], [235, 255, 7], [255, 184, 6], [255, 0, 0],
                    [255, 0, 245], [140, 140, 140], [160, 60, 255], [4, 250, 7], [0, 102, 200]], np.uint8)
if QUICK_TEST:
    OUT_ROOT += '_quick'
for d in (WORK, OUT_ROOT, DATA, ZIPS):
    os.makedirs(d, exist_ok=True)

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all(SEED)
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
print(f'GPU: {GPU} · batch {BATCH} · {str(AMP_DTYPE).split(".")[-1]} · {NUM_WORKERS} işçi · çıktılar: {OUT_ROOT}')
""")

md("## 3. Veri (RescueNet)\nDrive'da Model 1'den kalan önbellek varsa 2–3 dakikada açılır; yoksa indirilip küçültülür (ilk sefer 20–40 dk).")
code(r"""
import zipfile, io, shutil, subprocess, cv2
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

URLS = {'train': 'https://ndownloader.figshare.com/files/40581458',
        'val': 'https://ndownloader.figshare.com/files/40582916',
        'test': 'https://ndownloader.figshare.com/files/40583084'}
CACHE = f'{WORK}/rescuenet_{LONG_SIDE}.tar'

def prep_split(zip_path, split, out_root=DATA, long_side=LONG_SIDE):
    zf = zipfile.ZipFile(zip_path); names = zf.namelist()
    imgs = sorted(n for n in names if '-org-img/' in n and n.lower().endswith(('.jpg', '.jpeg', '.png')))
    labs = {os.path.basename(n)[:-len('_lab.png')]: n for n in names if '-label-img/' in n and n.endswith('_lab.png')}
    od_i, od_l = f'{out_root}/{split}/img', f'{out_root}/{split}/lbl'
    os.makedirs(od_i, exist_ok=True); os.makedirs(od_l, exist_ok=True)
    def work(n):
        sid = os.path.splitext(os.path.basename(n))[0]
        if os.path.exists(f'{od_l}/{sid}.png'): return 1
        if sid not in labs: return 0
        img = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)
        lab = np.array(Image.open(io.BytesIO(zf.read(labs[sid]))))
        lab = lab[..., 0] if lab.ndim == 3 else lab
        h, w = lab.shape; s = long_side / max(h, w); size = (round(w * s), round(h * s))
        cv2.imwrite(f'{od_i}/{sid}.jpg', cv2.resize(img, size, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(f'{od_l}/{sid}.png', cv2.resize(lab.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST))
        return 1
    with ThreadPoolExecutor(8) as ex:
        print(f'{split}: {sum(ex.map(work, imgs))} / {len(imgs)} görüntü hazır')

if os.path.exists(CACHE) and not os.listdir(DATA):
    print('Drive önbelleğinden açılıyor...')
    subprocess.run(['tar', '-xf', CACHE, '-C', os.path.dirname(DATA)], check=True)
elif not all(os.path.isdir(f'{DATA}/{s}/lbl') and len(os.listdir(f'{DATA}/{s}/lbl')) > 0 for s in URLS):
    for split, url in URLS.items():
        zp = f'{ZIPS}/{split}.zip'
        if not os.path.exists(zp):
            print(f'{split} indiriliyor...'); subprocess.run(['wget', '-q', '-O', zp, url], check=True)
        prep_split(zp, split); os.remove(zp)
    subprocess.run(['tar', '-cf', CACHE, '-C', os.path.dirname(DATA), os.path.basename(DATA)], check=True)

ids_of = lambda split: sorted(f[:-4] for f in os.listdir(f'{DATA}/{split}/lbl'))
train_ids, val_ids, test_ids = ids_of('train'), ids_of('val'), ids_of('test')
print(f'eğitim {len(train_ids)} · doğrulama {len(val_ids)} · test {len(test_ids)}')

stats_f = f'{WORK}/train_stats_{LONG_SIDE}.json'
if os.path.exists(stats_f):
    st = json.load(open(stats_f))
else:
    counts = np.zeros(NC, np.int64); rare = {}
    for sid in train_ids:
        c = np.bincount(cv2.imread(f'{DATA}/train/lbl/{sid}.png', cv2.IMREAD_UNCHANGED).ravel(), minlength=NC)[:NC]
        counts += c; rare[sid] = int(c[RARE_CLASSES].sum())
    st = {'counts': counts.tolist(), 'rare': rare}; json.dump(st, open(stats_f, 'w'))
counts = np.array(st['counts'], np.float64); freq = counts / counts.sum()
CLASS_W = np.clip(np.median(freq[freq > 0]) / np.maximum(freq, 1e-12), 0.2, 10.0)
rare_ids = [s for s in train_ids if st['rare'][s] > 0]
for i, c in enumerate(CLASSES_TR):
    print(f'{i:2d} {c:16s} piksel %{100 * freq[i]:6.2f}  ağırlık {CLASS_W[i]:5.2f}')
""")

md("## 4. Veri kümesi ve veri artırımı (Model 1 ile aynı)\nÇok ölçekli kırpma (yarısı kapalı yol / yıkılmış bina etrafından), çevirme, 90° döndürme, renk oynaması, %30 olasılıkla kopyala-yapıştır; kapalı yol içeren görüntüler 3 kat sık örneklenir.")
code(r"""
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255

def load(split, sid):
    return (cv2.cvtColor(cv2.imread(f'{DATA}/{split}/img/{sid}.jpg'), cv2.COLOR_BGR2RGB),
            cv2.imread(f'{DATA}/{split}/lbl/{sid}.png', cv2.IMREAD_UNCHANGED))

def rand_crop(img, lbl, force_rare=False):
    cs = int(round(CROP / random.uniform(*SCALE))); h, w = lbl.shape
    if h < cs or w < cs:
        ph, pw = max(cs - h, 0), max(cs - w, 0)
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        lbl = cv2.copyMakeBorder(lbl, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=255); h, w = lbl.shape
    y0 = x0 = None
    if force_rare or random.random() < RARE_CROP_P:
        ys, xs = np.nonzero(np.isin(lbl, RARE_CLASSES))
        if len(ys):
            i = random.randrange(len(ys))
            y0 = int(np.clip(ys[i] - cs // 2 + random.randint(-cs // 4, cs // 4), 0, h - cs))
            x0 = int(np.clip(xs[i] - cs // 2 + random.randint(-cs // 4, cs // 4), 0, w - cs))
    if y0 is None:
        y0, x0 = random.randint(0, h - cs), random.randint(0, w - cs)
    ic, lc = img[y0:y0 + cs, x0:x0 + cs], lbl[y0:y0 + cs, x0:x0 + cs]
    return (cv2.resize(ic, (CROP, CROP), interpolation=cv2.INTER_LINEAR if cs < CROP else cv2.INTER_AREA),
            cv2.resize(lc, (CROP, CROP), interpolation=cv2.INTER_NEAREST))

def geo_aug(img, lbl):
    if random.random() < 0.5: img, lbl = img[:, ::-1], lbl[:, ::-1]
    if random.random() < 0.5: img, lbl = img[::-1], lbl[::-1]
    k = random.randint(0, 3); return np.rot90(img, k), np.rot90(lbl, k)

def color_aug(img):
    img = img.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-20, 20)
    if random.random() < 0.5:
        g = img.mean(axis=2, keepdims=True); img = g + (img - g) * random.uniform(0.7, 1.3)
    if random.random() < 0.2: img = cv2.GaussianBlur(img, (5, 5), 0)
    return np.clip(img, 0, 255)

def to_tensor(img, lbl):
    x = (img.astype(np.float32) - MEAN) / STD
    return (torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))),
            torch.from_numpy(np.ascontiguousarray(lbl).astype(np.int64)))

class TrainDS(Dataset):
    def __init__(self, ids): self.ids = ids
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        img, lbl = rand_crop(*load('train', self.ids[i]))
        if rare_ids and random.random() < COPY_PASTE_P:
            img2, lbl2 = rand_crop(*load('train', random.choice(rare_ids)), force_rare=True)
            m = np.isin(lbl2, RARE_CLASSES); img, lbl = img.copy(), lbl.copy(); img[m], lbl[m] = img2[m], lbl2[m]
        img, lbl = geo_aug(img, lbl)
        return to_tensor(color_aug(img), lbl)

class EvalDS(Dataset):
    def __init__(self, split, ids): self.split, self.ids = split, ids
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        x, y = to_tensor(*load(self.split, self.ids[i])); return x, y, self.ids[i]

def worker_init(wid):
    s = SEED * 1000 + wid + int(time.time()) % 1000; random.seed(s); np.random.seed(s % 2**32)

def make_train_dl():
    w = [RARE_IMG_WEIGHT if st['rare'][s] > 0 else 1.0 for s in train_ids]
    sampler = WeightedRandomSampler(w, num_samples=len(train_ids), replacement=True, generator=torch.Generator().manual_seed(SEED))
    kw = dict(persistent_workers=True, worker_init_fn=worker_init, prefetch_factor=4) if NUM_WORKERS > 0 else {}
    return DataLoader(TrainDS(train_ids), batch_size=BATCH, sampler=sampler, num_workers=NUM_WORKERS, drop_last=True,
                      pin_memory=DEVICE == 'cuda', **kw)
MAX_VAL = 20 if QUICK_TEST else None
val_dl = DataLoader(EvalDS('val', val_ids[:MAX_VAL]), batch_size=1, num_workers=NUM_WORKERS)
test_dl = DataLoader(EvalDS('test', test_ids[:MAX_VAL]), batch_size=1, num_workers=NUM_WORKERS)
""")

md("## 5. Modeller ve kayıp fonksiyonu\nHer model aynı arayüze sarılır: görüntü girer, 11 sınıflı logit çıkar. Kayıp tüm modellerde aynı: sınıf ağırlıklı çapraz entropi + OHEM (%30 en zor piksel) + Dice.")
code(r"""
import torch.nn as nn, torch.nn.functional as F
import segmentation_models_pytorch as smp
from transformers import SegformerForSemanticSegmentation, UperNetForSemanticSegmentation

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
USE_AMP = DEVICE == 'cuda'

class Wrap(nn.Module):
    def __init__(self, kind, net):
        super().__init__(); self.kind, self.net = kind, net
    def forward(self, x):
        # bazı RescueNet görüntüleri 1024×767: CNN kodlayıcılar 32'nin katı ister → doldur, sonra kırp
        h, w = x.shape[-2:]; ph, pw = (-h) % 32, (-w) % 32
        if ph or pw: x = F.pad(x, (0, pw, 0, ph), mode='reflect')
        out = self.net(pixel_values=x).logits if self.kind.startswith('hf') else self.net(x)
        if ph or pw: out = F.interpolate(out, size=(h + ph, w + pw), mode='bilinear', align_corners=False)[..., :h, :w]
        return out

def build(name):
    kind, arch, enc, _, _ = MODELS[name]
    lab = dict(num_labels=NC, id2label=dict(enumerate(CLASSES)), label2id={c: i for i, c in enumerate(CLASSES)}, ignore_mismatched_sizes=True)
    if kind == 'hf_segformer':
        net = SegformerForSemanticSegmentation.from_pretrained(arch, **lab)
    elif kind == 'hf_upernet':
        net = UperNetForSemanticSegmentation.from_pretrained(arch, **lab)
        net.config.use_auxiliary_head = False; net.auxiliary_head = None
    else:
        extra = {'decoder_attention_type': 'scse'} if arch == 'Unet' else {}
        net = getattr(smp, arch)(encoder_name=enc, encoder_weights='imagenet', classes=NC, **extra)
    return Wrap(kind, net).to(DEVICE).to(memory_format=torch.channels_last)

class SegLoss(nn.Module):
    def __init__(self, class_w):
        super().__init__(); self.register_buffer('w', torch.tensor(class_w, dtype=torch.float32))
    def forward(self, logits, target):
        logits = F.interpolate(logits.float(), size=target.shape[-2:], mode='bilinear', align_corners=False)
        valid = target != 255
        ce = F.cross_entropy(logits, target, weight=self.w, ignore_index=255, reduction='none')[valid]
        if ce.numel() == 0: return logits.sum() * 0
        k = max(1, int(ce.numel() * OHEM_FRAC))
        ce_loss = 0.5 * ce.mean() + 0.5 * ce.topk(k).values.mean()
        probs = logits.softmax(1) * valid.unsqueeze(1)
        oh = F.one_hot(torch.where(valid, target, torch.zeros_like(target)), NC).permute(0, 3, 1, 2).float() * valid.unsqueeze(1)
        inter, den = (probs * oh).sum((0, 2, 3)), probs.sum((0, 2, 3)) + oh.sum((0, 2, 3))
        present = oh.sum((0, 2, 3)) > 0
        return ce_loss + DICE_W * (1 - (2 * inter + 1) / (den + 1))[present].mean()

crit = SegLoss(CLASS_W).to(DEVICE)
""")

md("## 6. Değerlendirme\nKarışıklık matrisi (IoU, kesinlik, duyarlılık, F1, doğruluk) ve kapalı yol / açık yol için piksel düzeyinde **ROC ve PR eğrileri** (olasılıklar 1000 kutuya toplanır; bellek gerektirmez). Testte yatay çevirme TTA kullanılır.")
code(r"""
BINS = 1000
@torch.no_grad()
def evaluate(model, dl, tta=False, roc_classes=(8, 7)):
    model.eval()
    cm = np.zeros((NC, NC), np.int64)
    hist = {c: np.zeros((2, BINS), np.int64) for c in roc_classes}       # [negatif, pozitif] × olasılık kutusu
    for x, y, _ in dl:
        x = x.to(DEVICE).to(memory_format=torch.channels_last)
        with torch.autocast(device_type='cuda', dtype=AMP_DTYPE, enabled=USE_AMP):
            lg = model(x)
            if tta: lg = lg + model(x.flip(-1)).flip(-1)
        lg = F.interpolate(lg.float(), size=y.shape[-2:], mode='bilinear', align_corners=False)
        pr = lg.softmax(1)
        gt = y.to(DEVICE); m = gt != 255
        pred = lg.argmax(1)
        cm += torch.bincount(NC * gt[m] + pred[m], minlength=NC * NC).reshape(NC, NC).cpu().numpy()
        for c in roc_classes:
            b = (pr[:, c][m] * (BINS - 1)).long(); pos = (gt[m] == c)
            hist[c][0] += torch.bincount(b[~pos], minlength=BINS).cpu().numpy()
            hist[c][1] += torch.bincount(b[pos], minlength=BINS).cpu().numpy()
    model.train()
    tp = np.diag(cm); iou = tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)
    return iou, float(iou[1:].mean()), cm, hist

def curves(h):
    neg, pos = h[0][::-1].cumsum(), h[1][::-1].cumsum()            # eşik yüksekten düşüğe
    tpr, fpr = pos / max(pos[-1], 1), neg / max(neg[-1], 1)
    prec = pos / np.maximum(pos + neg, 1)
    roc_auc = float(getattr(np, 'trapezoid', getattr(np, 'trapz', None))(np.r_[0, tpr], np.r_[0, fpr]))
    ap = float(np.sum(np.diff(np.r_[0, tpr]) * prec))
    return fpr, tpr, prec, roc_auc, ap

def all_metrics(cm, hist):
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    prec, rec = tp / np.maximum(tp + fp, 1), tp / np.maximum(tp + fn, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12); iou = tp / np.maximum(tp + fp + fn, 1)
    fg = slice(1, None)
    out = {'Piksel doğruluğu (Accuracy)': tp.sum() / cm.sum(), 'mIoU': iou[fg].mean(),
           'Makro kesinlik': prec[fg].mean(), 'Makro duyarlılık': rec[fg].mean(), 'Makro F1': f1[fg].mean(),
           'Kapalı yol kesinlik': prec[8], 'Kapalı yol duyarlılık': rec[8], 'Kapalı yol F1': f1[8], 'Kapalı yol IoU': iou[8],
           'Açık yol IoU': iou[7]}
    for c, tag in ((8, 'Kapalı yol'), (7, 'Açık yol')):
        _, _, _, ra, ap = curves(hist[c]); out[f'{tag} ROC-AUC'] = ra; out[f'{tag} PR-AUC'] = ap
    return out, dict(precision=prec, recall=rec, f1=f1, iou=iou)
""")

md("## 7. Eğitim döngüsü\nHer model için: AdamW, ısınmalı doğrusal azalan öğrenme oranı, bf16 karışık duyarlık, gradyan kırpma 1,0. Her epoch sonunda doğrulama mIoU'su ölçülür, en iyi model saklanır, Drive'a kayıt alınır.")
code(r"""
from transformers import get_polynomial_decay_schedule_with_warmup
from tqdm.auto import tqdm

def train_one(name):
    kind, arch, enc, lr, epochs = MODELS[name]
    out = f'{OUT_ROOT}/{name}'; os.makedirs(out, exist_ok=True)
    if os.path.exists(f'{out}/test_metrics.json'):
        print(f'{name}: zaten bitmiş, atlanıyor'); return
    seed_all(SEED)
    model = build(name)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    train_dl = make_train_dl()
    max_steps = 40 if QUICK_TEST else None
    spe = min(len(train_dl), max_steps or len(train_dl)); epochs = 1 if QUICK_TEST else epochs
    total = epochs * spe
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = get_polynomial_decay_schedule_with_warmup(opt, min(500, total // 10), total, power=1.0)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP and AMP_DTYPE == torch.float16)
    ck_f = f'{out}/ckpt_last.pt'; start, best, hist = 0, -1.0, []
    if os.path.exists(ck_f):
        ck = torch.load(ck_f, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        scaler.load_state_dict(ck['scaler']); start, best, hist = ck['epoch'] + 1, ck['best'], ck['hist']
        print(f'{name}: kayıttan devam, epoch {start}')
    print(f'=== {NICE[name]} · {n_par:.1f} M parametre · {epochs} epoch × {spe} adım · lr {lr}')
    t_train = sum(h['min'] for h in hist) * 60
    model.train()
    for ep in range(start, epochs):
        te, run, n = time.time(), 0.0, 0
        for step, (x, y) in enumerate(tqdm(train_dl, total=spe, desc=f'{name} {ep + 1}/{epochs}', leave=False)):
            if max_steps and step >= max_steps: break
            x = x.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last); y = y.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type='cuda', dtype=AMP_DTYPE, enabled=USE_AMP):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
            run += loss.item(); n += 1
            if step == min(9, spe - 2): t10, n10 = time.time(), n
        sec = time.time() - te; t_train += sec
        rec = {'epoch': ep + 1, 'loss': run / max(n, 1), 'min': sec / 60}
        if QUICK_TEST:                                                    # tam epoch süresi tahmini
            per_step = (time.time() - t10) / max(n - n10, 1); rec['tahmini_epoch_dk'] = per_step * len(train_dl) / 60
        iou, miou, _, _ = evaluate(model, val_dl)
        rec.update(val_miou=miou, val_blocked_iou=float(iou[8])); hist.append(rec)
        if miou > best:
            best = miou; torch.save(model.state_dict(), f'{out}/best.pt')
            json.dump({'epoch': ep + 1, 'miou': miou, 'iou': dict(zip(CLASSES, iou.round(4).tolist()))}, open(f'{out}/best_val.json', 'w'), indent=1)
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'scaler': scaler.state_dict(),
                    'epoch': ep, 'best': best, 'hist': hist}, ck_f)
        json.dump(hist, open(f'{out}/history.json', 'w'), indent=1)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()})

    # ---- test: en iyi doğrulama modeli, 450 görülmemiş görüntü, çevirme TTA ----
    model.load_state_dict(torch.load(f'{out}/best.pt', map_location=DEVICE))
    iou, miou, cm, hroc = evaluate(model, test_dl, tta=True)
    summ, per = all_metrics(cm, hroc)
    # hız: TTA'sız, 1024×768 tek görüntü
    x = torch.randn(1, 3, 768, 1024, device=DEVICE).to(memory_format=torch.channels_last); model.eval()
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=AMP_DTYPE, enabled=USE_AMP):
        sync = torch.cuda.synchronize if DEVICE == 'cuda' else (lambda: None)
        reps = 20 if DEVICE == 'cuda' else 2
        for _ in range(3): model(x)
        sync(); t = time.time()
        for _ in range(reps): model(x)
        sync()
    summ.update({'Parametre (M)': n_par, 'Çıkarım (ms/görüntü)': 1000 * (time.time() - t) / reps,
                 'Eğitim süresi (saat)': t_train / 3600, 'Epoch': epochs, 'En iyi epoch': json.load(open(f'{out}/best_val.json'))['epoch'],
                 'GPU': GPU})
    np.save(f'{out}/test_cm.npy', cm); np.savez(f'{out}/test_roc_hist.npz', **{str(k): v for k, v in hroc.items()})
    json.dump({'summary': summ, 'per_class': {k: v.tolist() for k, v in per.items()}}, open(f'{out}/test_metrics.json', 'w'), indent=1, default=float)
    os.remove(ck_f) if not QUICK_TEST and os.path.exists(ck_f) else None        # Drive'da yer açmak için (best.pt kalır)
    print(f'{NICE[name]} TEST: mIoU {summ["mIoU"]:.3f} · kapalı yol IoU {summ["Kapalı yol IoU"]:.3f} · '
          f'F1 {summ["Kapalı yol F1"]:.3f} · ROC-AUC {summ["Kapalı yol ROC-AUC"]:.3f}')
    del model, opt; torch.cuda.empty_cache()
""")

md("## 8. Eğitimi başlat\n`QUICK_TEST = True` iken bu hücre her modelin tam epoch süresini tahmin edip toplam süreyi ve yaklaşık Colab işlem birimini (A100 ≈ 11,8 birim/saat, L4 ≈ 4,8 birim/saat) yazdırır. Rakamlara bakıp `EPOCHS_CMP` değerini bütçeye göre seçin.")
code(r"""
todo = RUN_ONLY or list(MODELS)
for name in todo:
    train_one(name)

if QUICK_TEST:
    rate = 11.8 if BIG else (4.8 if 'L4' in GPU else 1.8)
    tot = 0
    print(f'\nSÜRE TAHMİNİ ({GPU}; doğrulama dahil değil, ~%10 ekleyin)')
    for name in todo:
        h = json.load(open(f'{OUT_ROOT}/{name}/history.json'))[0]
        ep = MODELS[name][4]; hours = h['tahmini_epoch_dk'] * ep / 60; tot += hours
        print(f'  {NICE[name]:28s} {h["tahmini_epoch_dk"]:5.1f} dk/epoch × {ep:3d} = {hours:5.1f} saat')
    print(f'  TOPLAM ≈ {tot:.1f} saat ≈ {tot * rate:.0f} işlem birimi')
""")

md("## 9. Karşılaştırma tablosu ve grafikler\nBiten tüm modellerden karşılaştırma tablolarını ve şekillerini üretir: `comparison_table.csv`, `class_iou.csv`, ROC/PR eğrileri, karışıklık matrisleri, sınıf IoU ısı haritası, eğitim eğrileri ve aynı test görüntülerinde örnek tahminler.")
code(r"""
import pandas as pd, matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'figure.facecolor': 'white'})
FIG = f'{OUT_ROOT}/figures'; os.makedirs(FIG, exist_ok=True)
done = [n for n in MODELS if os.path.exists(f'{OUT_ROOT}/{n}/test_metrics.json')]
M = {n: json.load(open(f'{OUT_ROOT}/{n}/test_metrics.json')) for n in done}
T = pd.DataFrame({NICE[n]: M[n]['summary'] for n in done}).T
T.to_csv(f'{OUT_ROOT}/comparison_table.csv', float_format='%.4f')
IOU = pd.DataFrame({NICE[n]: M[n]['per_class']['iou'] for n in done}, index=CLASSES_TR).T
IOU.to_csv(f'{OUT_ROOT}/class_iou.csv', float_format='%.4f')
show = ['Piksel doğruluğu (Accuracy)', 'mIoU', 'Makro kesinlik', 'Makro duyarlılık', 'Makro F1',
        'Kapalı yol kesinlik', 'Kapalı yol duyarlılık', 'Kapalı yol F1', 'Kapalı yol IoU', 'Kapalı yol ROC-AUC', 'Kapalı yol PR-AUC',
        'Parametre (M)', 'Çıkarım (ms/görüntü)', 'Eğitim süresi (saat)', 'Epoch']
pd.set_option('display.width', 250)
print(T[show].astype(float).round(3).to_string())

cols = plt.cm.tab10(np.arange(len(done)))
fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
for i, n in enumerate(done):
    h = np.load(f'{OUT_ROOT}/{n}/test_roc_hist.npz')['8']
    fpr, tpr, prec, ra, ap = curves(h)
    ax[0].plot(fpr, tpr, color=cols[i], lw=1.6, label=f'{NICE[n]} ({ra:.3f})')
    ax[1].plot(tpr, prec, color=cols[i], lw=1.6, label=f'{NICE[n]} ({ap:.3f})')
ax[0].plot([0, 1], [0, 1], ':', color='grey')
ax[0].set(xlabel='Yanlış pozitif oranı', ylabel='Doğru pozitif oranı', title='Kapalı yol · ROC (piksel düzeyi, test)')
ax[1].set(xlabel='Duyarlılık', ylabel='Kesinlik', title='Kapalı yol · kesinlik–duyarlılık')
for a in ax: a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{FIG}/stage1_roc_pr.png', dpi=200); plt.show()

nr = math.ceil(len(done) / 4)
fig, axs = plt.subplots(nr, 4, figsize=(20, 5 * nr))
for a in axs.ravel(): a.axis('off')
for a, n in zip(axs.ravel(), done):
    cm = np.load(f'{OUT_ROOT}/{n}/test_cm.npy')[1:, 1:]; cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    a.axis('on'); a.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    a.set_xticks(range(NC - 1)); a.set_xticklabels(CLASSES_TR[1:], rotation=90, fontsize=7)
    a.set_yticks(range(NC - 1)); a.set_yticklabels(CLASSES_TR[1:], fontsize=7); a.set_title(NICE[n], fontsize=10)
    for (i, j), v in np.ndenumerate(cmn):
        if v >= 0.05: a.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6, color='white' if v > 0.5 else 'black')
plt.suptitle('Normalize karışıklık matrisleri (satır = gerçek sınıf) · RescueNet test'); plt.tight_layout()
plt.savefig(f'{FIG}/stage1_confusion.png', dpi=200); plt.show()

fig, ax = plt.subplots(figsize=(12, 0.6 * len(done) + 2))
v = IOU.iloc[:, 1:].values * 100
ax.imshow(v, cmap='YlGn', vmin=0, vmax=100, aspect='auto')
ax.set_xticks(range(v.shape[1])); ax.set_xticklabels(IOU.columns[1:], rotation=30, ha='right'); ax.set_yticks(range(len(done))); ax.set_yticklabels(IOU.index)
for (i, j), x in np.ndenumerate(v): ax.text(j, i, f'{x:.1f}', ha='center', va='center', fontsize=9)
ax.set_title('Sınıf bazında test IoU (%)'); plt.tight_layout(); plt.savefig(f'{FIG}/stage1_class_iou.png', dpi=200); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for i, n in enumerate(done):
    h = json.load(open(f'{OUT_ROOT}/{n}/history.json'))
    ax[0].plot([r['epoch'] for r in h], [r['loss'] for r in h], color=cols[i], label=NICE[n])
    ax[1].plot([r['epoch'] for r in h], [r['val_miou'] for r in h], color=cols[i], label=NICE[n])
ax[0].set(xlabel='epoch', ylabel='eğitim kaybı'); ax[1].set(xlabel='epoch', ylabel='doğrulama mIoU'); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{FIG}/stage1_training_curves.png', dpi=200); plt.show()
""")

md("## 10. Örnek tahminler: aynı 3 test görüntüsünde tüm modeller")
code(r"""
def colorize(lbl):
    out = PALETTE[np.clip(lbl, 0, NC - 1)].copy(); out[lbl == 255] = 255; return out
cand = [s for s in test_ids if (cv2.imread(f'{DATA}/test/lbl/{s}.png', cv2.IMREAD_UNCHANGED) == 8).mean() > 0.02][:3]
fig, axs = plt.subplots(len(cand), len(done) + 2, figsize=(3.2 * (len(done) + 2), 2.6 * len(cand)))
axs = np.atleast_2d(axs)
for r, sid in enumerate(cand):
    img, lbl = load('test', sid); axs[r, 0].imshow(img); axs[r, 1].imshow(colorize(lbl))
    axs[0, 0].set_title('görüntü'); axs[0, 1].set_title('gerçek etiket')
for c, n in enumerate(done):
    model = build(n); model.load_state_dict(torch.load(f'{OUT_ROOT}/{n}/best.pt', map_location=DEVICE)); model.eval()
    for r, sid in enumerate(cand):
        img, _ = load('test', sid); x, _ = to_tensor(img, np.zeros(img.shape[:2], np.uint8))
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=AMP_DTYPE, enabled=USE_AMP):
            x = x[None].to(DEVICE).to(memory_format=torch.channels_last); lg = model(x) + model(x.flip(-1)).flip(-1)
        pr = F.interpolate(lg.float(), size=img.shape[:2], mode='bilinear').argmax(1)[0].cpu().numpy()
        axs[r, c + 2].imshow(colorize(pr)); axs[0, c + 2].set_title(NICE[n], fontsize=9)
    del model; torch.cuda.empty_cache()
for a in axs.ravel(): a.axis('off')
plt.tight_layout(); plt.savefig(f'{FIG}/stage1_examples.png', dpi=150); plt.show()
print('Sonuç klasörü:', OUT_ROOT, '→ comparison_table.csv, class_iou.csv, figures/, */history.json')
""")

nb = {'cells': cells, 'metadata': {'accelerator': 'GPU', 'colab': {'gpuType': 'A100', 'provenance': []},
                                   'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                                   'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 0}
for c in cells:
    c['source'] = c['source']
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Segmentation_Multi_Model.ipynb')
json.dump(nb, open(out, 'w'), ensure_ascii=False, indent=1)
print(out, len(cells), 'hücre')
