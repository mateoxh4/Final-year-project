import torch
import torch.nn as nn
import math


# Transformer autoencoder

class PositionalEncoding(nn.Module):
    # injects position info feature embeddings so the transformer knows feature order

    def __init__(self, d_model: int, max_len: int = 10):
        # d_model - size of the embedding vector
        # max_len - max sequence length supported
        super().__init__()

        pe = torch.zeros(max_len, d_model)  # stores positional encodings
        position = torch.arange(0, max_len).unsqueeze(1).float()
        # creates a column vector of position indices
        div_term = torch.exp(  # computes the frequency scaling term
            torch.arange(0, d_model, 2).float()  # even embedding dimensions
            * (-math.log(10000.0) / d_model)
            # transformer positional encoding frequency formula
        )

        pe[:, 0::2] = torch.sin(position * div_term)   # even dims - sine
        pe[:, 1::2] = torch.cos(position * div_term)   # odd  dims - cosine

        # registers pe as a non-learnable buffer so it moves to gpu
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # adds positional encoding to the input embeddings
        # x - (batch, seq_len, d_model)
        return x + self.pe[:, :x.size(1)]
        # slices pe to match the sequence length and adds it


class TransformerAutoencoder(nn.Module):
    def __init__(
        self,
        num_features: int = 7,  # nr of input features per packet
        d_model:      int = 64,  # embedding dimension
        nhead:        int = 4,  # nr of attention heads
        num_layers:   int = 2,  # nr of stacked encoder and decoder layers
        dropout:      float = 0.1,  # dropout probability
    ):
        super().__init__()

        assert d_model % nhead == 0, "d_model must be divisible by nhead"

        self.num_features = num_features  # stores nr features for use in forward pass
        self.embedding = nn.Linear(1, d_model)
        # maps each scalar feature value to a d_model dimensional vector
        self.positional_encoding = PositionalEncoding(d_model, max_len=num_features)
        # applies sinusoidal positional encoding

        # defines a single transformer encoder block
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,  # standard 4× expansion
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # pre-ln - more stable training
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,  # stacks the encoder block num_layers times
            norm=nn.LayerNorm(d_model),
            # applies layer normalisation after the final encoder layer
        )

        # compresses the encoder output to a smaller latent space
        # forces the model to learn compact features.
        bottleneck_dim = d_model // 2
        self.bottleneck = nn.Linear(d_model, bottleneck_dim)
        self.bottleneck_up = nn.Linear(bottleneck_dim, d_model)

        # defines a single decoder block
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        # maps each decoder output token back to a single scalar value
        self.output_layer = nn.Linear(d_model, 1)

        # applies xavier weight initialisation to all linear layers
        self._init_weights()

    def _init_weights(self):
        # xavier uniform init for all Linear layers
        for module in self.modules():  # iterates over every submodule in the network
            if isinstance(module, nn.Linear):  # checks if linear layer
                nn.init.xavier_uniform_(module.weight)
                # initialises weights using xavier uniform distribution
                if module.bias is not None:  # checks if layer has bias term
                    nn.init.zeros_(module.bias)  # all bias values to 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # defines the forward pass through the full pipeline
        x = x.unsqueeze(-1)  # (batch, 7, 1)
        x = self.embedding(x)  # (batch, 7, d_model)
        x = self.positional_encoding(x)  # (batch, 7, d_model)

        # encode
        memory = self.encoder(x)  # (batch, 7, d_model)

        # bottleneck
        memory = torch.relu(self.bottleneck(memory))  # (batch, 7, d_model//2)
        memory = torch.relu(self.bottleneck_up(memory))  # (batch, 7, d_model)

        # decode
        reconstructed = self.decoder(x, memory)  # (batch, 7, d_model)

        # project back to scalar per feature
        out = self.output_layer(reconstructed)  # (batch, 7, 1)
        return out.squeeze(-1)  # (batch, 7)

    def get_latent(self, x: torch.Tensor) -> torch.Tensor:
        # extracts the bottleneck latent representation for a batch of inputs
        x = x.unsqueeze(-1)  # adds token dimension
        x = self.embedding(x)  # each token to d_model dimensions
        x = self.positional_encoding(x)  # adds pe
        memory = self.encoder(x)  # passes through the encoder
        latent = torch.relu(self.bottleneck(memory))
        # applies bottleneck compression and returns latent representation
        return latent


#  LSTM autoencoder
class LSTMAutoencoder(nn.Module):
    def __init__(
        self,
        num_features: int = 7,  # input sequence length
        hidden_dim:   int = 64,  # lstm hidden size
        num_layers:   int = 2,  # nr of stacked lstm layers
        dropout:      float = 0.1,  # dropout between lstm layers
    ):
        super().__init__()

        self.num_features = num_features  # stores sequence length
        self.hidden_dim = hidden_dim  # stores hidden dimension for decoder input construction
        self.num_layers = num_layers  # stores nr of layers

        lstm_dropout = dropout if num_layers > 1 else 0.0

        # encoder
        # reads all 7 features and compresses them into a hidden state
        self.encoder_lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )

        # decoder
        # reconstructs the sequence from the encoder bottleneck state
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )

        # output projection
        # maps each decoder output back to a single scalar value per time step
        self.output_layer = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        batch_size = x.size(0)

        x_seq = x.unsqueeze(-1)  # (batch, 7, 1)

        # encode
        _, (hidden, cell) = self.encoder_lstm(x_seq)  # hidden: (layers, batch, hidden_dim)

        # repeats the final hidden state as input to each decoder step
        # forces the decoder to reconstruct entirely from the bottleneck
        decoder_input = hidden[-1].unsqueeze(1).repeat(
            1, self.num_features, 1
        )  # (batch, 7, hidden_dim)

        # decode
        decoder_out, _ = self.decoder_lstm(
            decoder_input, (hidden, cell)
        )  # (batch, 7, hidden_dim)

        # projects back to scalar per time step
        out = self.output_layer(decoder_out)  # (batch, 7, 1)
        return out.squeeze(-1)  # (batch, 7)

    def get_latent(self, x: torch.Tensor) -> torch.Tensor:

        x_seq = x.unsqueeze(-1)  # adds feature dimension
        _, (hidden, _) = self.encoder_lstm(x_seq)
        return hidden[-1]   # last layer's hidden state


if __name__ == "__main__":
    # verifies that both models produce correct output shapes and prints parameter counts

    batch = torch.randn(16, 7)

    # tests the transformer autoencoder
    t_model = TransformerAutoencoder()
    t_out = t_model(batch)
    t_lat = t_model.get_latent(batch)

    t_params = sum(p.numel() for p in t_model.parameters() if p.requires_grad)

    print(" -- TransformerAutoencoder ")
    print(f"  Input shape   : {batch.shape}")
    print(f"  Output shape  : {t_out.shape}")
    print(f"  Latent shape  : {t_lat.shape}")
    print(f"  Trainable params: {t_params:,}")
    print()

    # tests the lstm autoencoder baseline
    l_model = LSTMAutoencoder()
    l_out = l_model(batch)
    l_lat = l_model.get_latent(batch)

    l_params = sum(p.numel() for p in l_model.parameters() if p.requires_grad)

    print("=== LSTMAutoencoder ===")
    print(f"  Input shape   : {batch.shape}")
    print(f"  Output shape  : {l_out.shape}")
    print(f"  Latent shape  : {l_lat.shape}")
    print(f"  Trainable params: {l_params:,}")
