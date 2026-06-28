import torch.nn as nn
from transformers import AutoModel


class TextRegresor(nn.Module):

    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained("DeepPavlov/rubert-base-cased")
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.regressor = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state[:, 0, :]# тут беру cls, можно было ещё пулинг от всего сделать
        return self.regressor(self.dropout(cls)).squeeze(-1)