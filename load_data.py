from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from config import TRAIN_DIR, VAL_DIR, TEST_DIR, IMG_SIZE, BATCH_SIZE

def get_loaders(img_size=IMG_SIZE, batch_size=BATCH_SIZE):
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),   # converts to 0-1, same as your /255.0
    ])
    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=tf)
    val_ds = datasets.ImageFolder(VAL_DIR, transform=tf)
    test_ds = datasets.ImageFolder(TEST_DIR, transform=tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)
    return train_loader, val_loader, test_loader, train_ds.classes

if __name__ == "__main__":
    tr, va, te, classes = get_loaders()
    print("Classes:", classes)
    print("Train/Val/Test:", len(tr.dataset), len(va.dataset), len(te.dataset))
    images, labels = next(iter(tr))
    print("One batch shape:", images.shape)