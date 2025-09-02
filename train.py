


# ---------------------------
# Dataset
# ---------------------------
"(class)" 
(#Dataset): 
    def __init__(self, root: str, classes: List[str], clip_len: int = 40, augment: bool = True): # type: ignore
        self.items = []
        self.classes = classes
        self.clip_len = clip_len
        self.augment = augment
        for i, c in enumerate(classes):
            files = sorted(glob(os.path.join(root, c, "*.npz")))
            for f in files:
                self.items.append((f, i))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        with np.load(path) as npz:
            frames = npz["frames"]  # (T,H,W) uint8
        frames = frames.astype(np.float32) / 255.0  # normalize
        T = frames.shape[0]
        if T >= self.clip_len:
            start = np.random.randint(0, T - self.clip_len + 1)
            frames = frames[start:start + self.clip_len]
        else:
            pad = self.clip_len - T
            last = np.repeat(frames[-1:], pad, axis=0)
            frames = np.concatenate([frames, last], axis=0)
        # simple augmentation: horizontal flip with 50% prob
        if self.augment and np.random.rand() < 0.5:
            frames = frames[:, :, ::-1].copy()
        # shape to (C,T,H,W) with C=1 (grayscale)
        frames = frames[None, ...]
        return torch.from_numpy(frames).float(), torch.tensor(label, dtype=torch.long)

# ---------------------------
# Model builder
# ---------------------------
def build_model(num_classes: int, pretrained: bool = False):
    model = r3d_18(weights=None if not pretrained else "KINETICS400_V1")
    # r3d_18 expects 3-channel input. we will adapt it to 1 channel by
    # replacing first conv to accept 1 channel.
    old_conv = model.stem[0]
    new_conv = nn.Conv3d(1, old_conv.out_channels,
                         kernel_size=old_conv.kernel_size,
                         stride=old_conv.stride,
                         padding=old_conv.padding,
                         bias=False)
    # initialize new conv by averaging weights across input channels if pretrained
    with torch.no_grad():
        if old_conv.weight.shape[1] == 3:
            new_conv.weight[:] = old_conv.weight.mean(dim=1, keepdim=True)
    model.stem[0] = new_conv
    # replace head
    in_feats = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_feats, num_classes))
    return model

# ---------------------------
# Train / Eval utilities
# ---------------------------
def accuracy_top1(logits, y):
    return (logits.argmax(dim=1) == y).float().mean().item()

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    losses, accs = [], []
    for x, y in tqdm(loader, desc="Train", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        accs.append(accuracy_top1(logits, y))
    return float(np.mean(losses)), float(np.mean(accs))

@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    losses, accs = [], []
    for x, y in tqdm(loader, desc="Val", leave=False):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        losses.append(loss.item())
        accs.append(accuracy_top1(logits, y))
    return float(np.mean(losses)), float(np.mean(accs))

# ---------------------------
# Main
# ---------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", default="artifacts")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--clip_len", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--val_split", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    set_seed(args.seed)
    ensure_dir(args.out_dir)

    classes = sorted([d for d in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, d))])
    print("Languages detected:", classes)

    ds = MouthClipDataset(args.data_dir, classes, clip_len=args.clip_len, augment=True)
    n = len(ds)
    if n == 0:
        raise RuntimeError("No training data found. Did you run preprocess.py?")

    val_n = max(1, int(n * args.val_split))
    train_n = n - val_n
    train_ds, val_ds = random_split(ds, [train_n, val_n])
    # disable augmentation for val
    val_ds.dataset.augment = False

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = build_model(num_classes=len(classes), pretrained=False)
    device = torch.device(args.device)
    model = model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val = 0.0
    label_map = {i: c for i, c in enumerate(classes)}
    with open(os.path.join(args.out_dir, "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=2)

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        va_loss, va_acc = eval_epoch(model, val_loader, criterion, device)
        print(f"Epoch {epoch:02d} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | val loss {va_loss:.4f} acc {va_acc:.3f}")

        # save best
        if va_acc >= best_val:
            best_val = va_acc
            torch.save({"model": model.state_dict(), "classes": classes}, os.path.join(args.out_dir, "best.ckpt"))
    print("Training complete. Best val acc:", best_val)

if __name__ == "__main__":
    "_main_":()