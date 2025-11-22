from torch.utils.data import Dataset, DataLoader
import torch

class TrainTokens(Dataset):
    def __init__(self, tokens, context_length, stride):
        super().__init__()
        self.tokens = tokens
        self.context_length = context_length
        self.stride = stride

        self.inputs = []
        self.targets = []

        
        for i in range(0, len(tokens) - context_length, stride):
            input_chunk = tokens[i : i + context_length]
            target_chunk = tokens[i + 1 : i + 1 + context_length]
            self.inputs.append(input_chunk)
            self.targets.append(target_chunk)

    def __len__(self):
        return len(self.inputs)  

    def __getitem__(self, index):
        return torch.tensor(self.inputs[index]), torch.tensor(self.targets[index])

def create_dataloader(tokens, context_length, stride, batch_size=32, shuffle=True, num_workers=0):
    dataset = TrainTokens(tokens, context_length, stride)
    return DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


