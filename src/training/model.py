import torch
import torch.nn as nn

from src.training.constants import D_MODEL, N_HEADS, N_LAYERS, DROPOUT, N_FEATURES

class EEGTransformer(nn.Module):
    def __init__(self, n_channels: int):
        super().__init__()

        self.input_proj = nn.Linear(N_FEATURES, D_MODEL)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, D_MODEL))

        self.pos_embed = nn.Embedding(n_channels + 1, D_MODEL)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEADS,
            dim_feedforward=D_MODEL * 4,
            dropout=DROPOUT,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=N_LAYERS, enable_nested_tensor=False)

        self.head = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL, 1),
        )

        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x   = self.input_proj(x)                            

        cls = self.cls_token.expand(x.size(0), -1, -1)
        x   = torch.cat([cls, x], dim=1)                    

        pos = torch.arange(x.size(1), device=x.device)
        x   = x + self.pos_embed(pos)                      

        x = self.encoder(x)                                  
        return self.head(x[:, 0, :])                         
