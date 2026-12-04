import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import json

from model import TransformerAutoencoder, LSTMAutoencoder
from main_uwb import get_data, FEATURE_COLS

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# hyperparameters
NUM_FEATURES = len(FEATURE_COLS)  # 14 features for the uwb dataset, passed to model constructor
NUM_EPOCHS = 100   # max number of training epochs
BATCH_SIZE = 64
LEARNING_RATE = 1e-3  # initial learning rate for the adam optimiser
PATIENCE = 10    # number of epochs without improvement before early stopping triggers


class EarlyStopping:
    # monitors validation loss and stops training when it stops improving
    # saves the best model weights seen during training rather than the final weights

    def __init__(self, patience: int = 10, min_delta: float = 1e-6, path: str = "best_model.pth"):
        # patience: epochs to wait after last improvement before stopping
        # min_delta: minimum improvement to count as a new best
        # path: where to save the best model weights
        self.patience = patience  # stores patience value
        self.min_delta = min_delta  # stores minimum improvement threshold
        self.path = path  # stores checkpoint save path
        self.best_loss = np.inf  # initialises best loss to infinity
        self.counter = 0  # counts epochs without improvement
        self.best_epoch = 0  # records which epoch had the best loss

    def __call__(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        # called at the end of every epoch with the current validation loss
        # returns true if training should stop false if it should continue

        if val_loss < self.best_loss - self.min_delta:  # checks if validation loss has improved
            self.best_loss = val_loss  # updates best loss
            self.counter = 0  # resets patience counter
            self.best_epoch = epoch  # records best epoch
            torch.save(model.state_dict(), self.path)  # saves best weights
        else:
            self.counter += 1  # increments counter as no improvement seen

        return self.counter >= self.patience  # returns true when patience exhausted


def train_model(
    model: nn.Module,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
) -> dict:
    # trains a single model on the uwb dataset and returns its loss history
    model.to(device)  # moves model parameters to the selected device

    criterion = nn.MSELoss()  # mean squared error loss measures reconstruction quality
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # adam optimiser with adaptive learning rates for each parameter

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,  # optimiser whose learning rate will be adjusted
        mode="min",  # monitors for decreasing validation loss
        factor=0.5,  # halves the learning rate on plateau
        patience=5,  # waits 5 epochs before reducing learning rate
    )
    # automatically reduces learning rate when training plateaus

    checkpoint_path = f"uwb_{model_name}_best.pth"  # unique checkpoint filename for uwb-trained model
    early_stopping = EarlyStopping(patience=PATIENCE, path=checkpoint_path)
    # creates early stopping instance that saves best weights to the checkpoint path

    train_losses = []  # list to store average training loss per epoch
    val_losses = []  # list to store average validation loss per epoch

    print(f"\n{'='*60}")
    print(f"  Training on UWB dataset: {model_name}")  # shows which model is being trained
    print(f"  num_features = {NUM_FEATURES}")  # confirms 14 features are being used
    print(f"{'='*60}")

    for epoch in range(NUM_EPOCHS):  # loops through each epoch up to maximum

        # training phase
        model.train()  # enables training mode, activates dropout
        running_train_loss = 0.0  # accumulates total training loss for this epoch

        for batch in train_loader:  # loops through each mini-batch
            x = batch[0].to(device)  # moves batch to device

            optimizer.zero_grad()  # clears previous gradients
            reconstructed = model(x)  # forward pass through the model
            loss = criterion(reconstructed, x)  # computes mse reconstruction loss
            loss.backward()  # backpropagation to compute gradients

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            # clips gradients to prevent exploding gradients during training

            optimizer.step()  # updates model weights
            running_train_loss += loss.item()  # accumulates batch loss

        # validation phase
        model.eval()  # switches to evaluation mode, disables dropout
        running_val_loss = 0.0  # accumulates total validation loss

        with torch.no_grad():  # disables gradient computation for efficiency
            for batch in val_loader:  # loops through validation batches
                x = batch[0].to(device)  # moves validation batch to device
                reconstructed = model(x)  # forward pass
                loss = criterion(reconstructed, x)  # computes validation loss
                running_val_loss += loss.item()  # accumulates validation loss

        # epoch metrics
        avg_train = running_train_loss / len(train_loader)  # average training loss this epoch
        avg_val = running_val_loss / len(val_loader)  # average validation loss this epoch

        train_losses.append(avg_train)  # stores training loss for plotting
        val_losses.append(avg_val)  # stores validation loss for plotting

        scheduler.step(avg_val)  # checks whether to reduce learning rate

        print(
            f"  Epoch [{epoch+1:>3}/{NUM_EPOCHS}] "
            f"Train Loss: {avg_train:.6f}  "
            f"Val Loss: {avg_val:.6f}"
        )

        # early stopping check
        if early_stopping(avg_val, model, epoch + 1):  # checks if training should stop
            print(f"\n  Early stopping triggered after epoch {epoch+1}.")
            print(f"  Best val loss: {early_stopping.best_loss:.6f} "
                  f"at epoch {early_stopping.best_epoch}")
            break  # exits training loop

    model.load_state_dict(torch.load(checkpoint_path))
    # restores best weights rather than using final epoch weights
    print(f"\n  Best weights restored from epoch {early_stopping.best_epoch}.")

    return {
        "train_losses": train_losses,  # training loss history
        "val_losses": val_losses,  # validation loss history
        "best_epoch": early_stopping.best_epoch,  # epoch with best validation loss
        "best_val_loss": early_stopping.best_loss,  # best validation loss achieved
    }


if __name__ == "__main__":

    # loads uwb data
    X_train, X_val, scaler, train_labels, val_labels, train_locs, val_locs = get_data()
    # calls the uwb preprocessing pipeline

    # filters training data to only include los samples for unsupervised training
    los_mask = train_labels == 0  # boolean mask selecting only los training samples
    X_train_los = X_train[los_mask]  # filters training tensor to normal samples only
    print(f"\n  Training on LOS samples only: {X_train_los.shape[0]} samples")
    print(f"  Validation uses all samples : {X_val.shape[0]} samples")
    # validation uses all samples to measure anomaly detection

    train_dataset = TensorDataset(X_train_los)  # wraps los-only training tensor in dataset
    val_dataset = TensorDataset(X_val)  # wraps full validation tensor in dataset

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    # creates training batches shuffle prevents model learning sample order
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    # creates validation batches no shuffle for consistent evaluation

    # train transformer
    transformer = TransformerAutoencoder(num_features=NUM_FEATURES)
    transformer_history = train_model(
        transformer, "transformer", train_loader, val_loader
    )
    torch.save(transformer.state_dict(), "uwb_transformer_autoencoder.pth")

    # train lstm
    lstm = LSTMAutoencoder(num_features=NUM_FEATURES)
    lstm_history = train_model(
        lstm, "lstm", train_loader, val_loader
    )
    torch.save(lstm.state_dict(), "uwb_lstm_autoencoder.pth")

    # saves training histories
    all_history = {
        "transformer": transformer_history,  # transformer loss curves
        "lstm": lstm_history,  # lstm loss curves
        "dataset": "UWB LOS/NLOS",  # dataset identifier for comparison plots
        "num_features": NUM_FEATURES,  # records feature count for reference
        "train_samples": X_train_los.shape[0],  # number of normal training samples used
    }

    with open("uwb_training_history.json", "w") as f:  # opens output file
        json.dump(all_history, f, indent=2)  # saves history as formatted json

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  UWB Training Complete.")
    print("  Saved:")
    print("    uwb_transformer_autoencoder.pth")  # transformer weights for uwb dataset
    print("    uwb_lstm_autoencoder.pth")  # lstm weights for uwb dataset
    print("    uwb_training_history.json")  # loss curves for both models
    print("="*60)

    t_params = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
    # counts transformer trainable parameters
    l_params = sum(p.numel() for p in lstm.parameters() if p.requires_grad)
    # counts lstm trainable parameters

    print(f"\n  Transformer trainable params : {t_params:,}")
    print(f"  LSTM        trainable params : {l_params:,}")
    print(f"\n  Transformer best epoch       : {transformer_history['best_epoch']}")
    print(f"  LSTM        best epoch       : {lstm_history['best_epoch']}")
    print(f"\n  Transformer best val loss    : {transformer_history['best_val_loss']:.6f}")
    print(f"  LSTM        best val loss    : {lstm_history['best_val_loss']:.6f}")
