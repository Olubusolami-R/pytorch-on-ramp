from torch.utils.data import Dataset
# the main purpose of this is to use with dataloader

class MyDataset(Dataset):
    def __init__(self, x_tensor, y_tensor):
        self.x=x_tensor
        self.y=y_tensor

    def __getitem__(self, index):
        return self.x[index], self.y[index]

    def __len__(self):
        return len(self.x)
