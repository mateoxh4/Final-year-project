import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import json
import os

from model import TransformerAutoencoder, LSTMAutoencoder
from main import get_data

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# hyperparameters
NUM_EPOCHS = 100  # max nr of full passes
BATCH_SIZE = 32  # nr of samples processed per training step
LEARNING_RATE = 1e-3  # initial step size
PATIENCE = 10    # stop if val loss doesn't improve for 10 epochs


class EarlyStopping:
    # monitors validation loss and stops training when it stops improving
    def __init__(self, patience: int = 10, min_delta: float = 1e-6, path: str = "best_model.pth"):
        self.patience = patience  # patience value
        self.min_delta = min_delta  # min improvement threshold
        self.path = path  # checkpoint save path
        self.best_loss = np.inf  # initialises the best loss to infinity
        self.counter = 0  # how many epochs have passed wo improvement
        self.best_epoch = 0  # which epoch produced the best validation loss

    def __call__(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        # saves model weights if a new best is found, else increments counter
        # returns true if training should stop
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_epoch = epoch
            torch.save(model.state_dict(), self.path)   # saves best weights
        else:
            self.counter += 1

        return self.counter >= self.patience


# training function
def train_model(
    model: nn.Module,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
) -> dict:
    # trains a single model and returns its loss history
    model.to(device)

    criterion = nn.MSELoss()  # mse loss measures reconstruction quality
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # adam optimiser updates model weights using adaptive learning rates

    # reduces learning rate when validation loss plateaus
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",  # monitors for a decreasing metric
        factor=0.5,  # halves the LR on plateau
        patience=5,  # waits 5 epochs wo improvement
    )

    checkpoint_path = f"{model_name}_best.pth"  # checkpoint filename
    early_stopping = EarlyStopping(patience=PATIENCE, path=checkpoint_path)
    # early stopping instance that saves best weights to the checkpoint path

    # lists to store avg trn/val loss for each epoch
    train_losses = []
    val_losses = []

    print(f"\n{'='*60}")
    print(f"  Training: {model_name}")
    print(f"{'='*60}")

    for epoch in range(NUM_EPOCHS):  # loops through each trn epoch up to the max

        # training phase
        model.train()
        running_train_loss = 0.0  # accumulates total training loss across all batches

        for batch in train_loader:  # loops through each mini batch
            x = batch[0].to(device)

            optimizer.zero_grad()  # clears gradients from the previous step
            reconstructed = model(x)  # passes the batch through the model
            loss = criterion(reconstructed, x)  # calculates mse between reconstruction and original input
            loss.backward()  # computes gradients

            # gradient clipping prevents exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()  # updates model weights using the computed gradients
            running_train_loss += loss.item()  # adds this batch loss to the epoch total

        # validation phase
        model.eval()
        running_val_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                x = batch[0].to(device)
                reconstructed = model(x)  # forward pass through the model
                loss = criterion(reconstructed, x)  # calculates validation reconstruction loss
                running_val_loss += loss.item()

        # epoch metrics
        # divides total loss by nr of batches to get avg
        avg_train = running_train_loss / len(train_loader)
        avg_val = running_val_loss / len(val_loader)

        # stores the avg trn/val loss for this epoch
        train_losses.append(avg_train)
        val_losses.append(avg_val)

        # step the LR scheduler
        scheduler.step(avg_val)

        print(
            f"  Epoch [{epoch+1:>3}/{NUM_EPOCHS}] "
            f"Train Loss: {avg_train:.6f}  "
            f"Val Loss: {avg_val:.6f}"
        )

        # early stopping check
        if early_stopping(avg_val, model, epoch + 1):
            print(f"\n  Early stopping triggered after epoch {epoch+1}.")
            print(f"  Best val loss: {early_stopping.best_loss:.6f} "
                  f"at epoch {early_stopping.best_epoch}")
            break

    # loads the best weights before returning
    model.load_state_dict(torch.load(checkpoint_path))
    print(f"\n  Best weights restored from epoch {early_stopping.best_epoch}.")

    history = {
        # lists of avg trn/val losses per epoch
        "train_losses": train_losses,
        "val_losses":   val_losses,
    }
    return history


if __name__ == "__main__":

    # loads data
    X_train, X_val, scaler, train_labels, val_labels = get_data()

    # wraps trn/val tensor in a dataset object
    train_dataset = TensorDataset(X_train)
    val_dataset = TensorDataset(X_val)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    # shuffle=true prevents the model learning sample ordering
    val_loader = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
    # shuffle=false keeps evaluation consistent

    # trains transformer
    transformer = TransformerAutoencoder()
    transformer_history = train_model(
        transformer, "transformer", train_loader, val_loader
    )  # trains the transformer and returns its loss history

    # saves final weights separately for detect.py / visualise.py
    torch.save(transformer.state_dict(), "transformer_autoencoder.pth")

    # train LSTM baseline
    lstm = LSTMAutoencoder()
    lstm_history = train_model(
        lstm, "lstm", train_loader, val_loader
    )  # trains the lstm and returns its loss history

    # saves final weights
    torch.save(lstm.state_dict(), "lstm_autoencoder.pth")

    # saves training histories
    # json lets visualise.py and evaluate.py reload them without re-running training
    all_history = {
        # stores transformer/lstm loss history under its key
        "transformer": transformer_history,
        "lstm": lstm_history,
    }

    with open("training_history.json", "w") as f:
        json.dump(all_history, f, indent=2)  # writes the history dict as formatted json

    print("\n" + "="*60)
    print("  Training complete.")
    print("  Saved:")
    print("    transformer_autoencoder.pth")  # trained transformer weights
    print("    lstm_autoencoder.pth")  # trained lstm weights
    print("    training_history.json")  # loss curves for both
    print("="*60)

    # counts all trainable parameters in the transformer/lstm
    t_params = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
    l_params = sum(p.numel() for p in lstm.parameters() if p.requires_grad)

    print(f"\n  Transformer trainable params : {t_params:,}")
    print(f"  LSTM        trainable params : {l_params:,}")
    print(f"\n  Transformer final val loss   : {transformer_history['val_losses'][-1]:.6f}")
    print(f"  LSTM        final val loss   : {lstm_history['val_losses'][-1]:.6f}")
