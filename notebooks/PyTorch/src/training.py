import torch
from torch import nn, Tensor, optim
import matplotlib.pyplot as plt

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

from torch.utils.data import DataLoader

# # Calculate accuracy (a classification metric)
# def accuracy_fn(y_true: Tensor, y_pred: Tensor) -> float:
#     """Calculates accuracy between truth labels and predictions.

#     Args:
#         y_true (torch.Tensor): Truth labels for predictions.
#         y_pred (torch.Tensor): Predictions to be compared to predictions.

#     Returns:
#         torch.float: Accuracy value between y_true and y_pred, e.g. 78.45
#     """
#     correct = torch.eq(y_true, y_pred).sum().item()
#     acc = (correct / len(y_pred)) * 100
#     return acc


def plot_loss_curves(results: dict[str, list[float]]):
    """Plots training curves of a results dictionary.

    Args:
        results (dict): dictionary containing list of values, e.g.
            {"train_loss": [...],
             "train_eval": [...],
             "test_loss": [...],
             "test_eval": [...]}
    """

    # Get the loss values of the results dictionary (training and test)
    loss = results["train_loss"]
    test_loss = results['test_loss']

    # Get the accuracy values of the results dictionary (training and test)
    accuracy = results['train_eval']
    test_accuracy = results['test_eval']

    # Figure out how many epochs there were
    epochs = range(len(results['train_loss']))

    # Setup a plot
    plt.figure(figsize=(15, 7))

    # Plot loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, loss, label='train_loss')
    plt.plot(epochs, test_loss, label='test_loss')
    plt.title('Loss')
    plt.xlabel('Epochs')
    plt.legend()

    # Plot accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, accuracy, label='train_evaluation')
    plt.plot(epochs, test_accuracy, label='test_evaluation')
    plt.title('Evaluation')
    plt.xlabel('Epochs')
    plt.legend()


def train_step(
        model: nn.Module,
        X: Tensor,
        y: Tensor,
        loss_fn: nn.Module,
        optimizer: optim.Optimizer,
        is_classification: bool=False,
        eval_fn=None
    ) -> tuple[Tensor, Tensor|None]:
    """
    Execute a simple training step on the model based on the data

        Wheter the data is a batch or a full dataset

    It uses the loss function to guide the optimizer

    It `does not` set the model to train mode

    *** Parameters
    * `X`: The training data
    * `y`: The labels corresponding to the training data
    * `loss_fn`: Measures of predictions error compared with the labels `y`.

            must receive the prediction and the labels in this specific order
    * `optimizer`: The optimizer used to calibrate the model parameters.

            must be previously set to work with the model parameter
    * `is_classification`: Wheter is a classification mode or not.

            If it is, is assumed that the `eval_fn` will require the use of `torch.argmax(dim=1)` to be applied on the predictions
    * `eval_fn`: Optional.

            A different function to measure the model current performance.

            Must receive the parameters in the Scikit Learn order (that is, labels/y first, then the predictions).

            Must return a torch.Tensor-compatible value.

    *** Returns
    * `loss`: the loss value
    * `eval`: the custom evaluation value, None if eval_fn is None
    """

    # Do the Forward Pass
    preds = model(X)

    # Calculate Loss
    loss = loss_fn(preds, y)

    # Optimizer Zero Grad
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Gradient Descent
    optimizer.step()

    eval = None
    if not eval_fn is None:
        p = preds.argmax(dim=1) if is_classification else preds
        eval = torch.tensor(eval_fn(y, p))

    return loss, eval


def test_step(
        model: nn.Module,
        X: Tensor,
        y: Tensor,
        loss_fn: nn.Module,
        is_classification: bool = False,
        eval_fn = None
    ) -> tuple[Tensor, Tensor|None]:
    """
    Execute a simple testing step on the model based on the data

        Wheter the data is a batch or a full dataset

    It `does not` set the model to eval mode nor inference mode

    *** Parameters
    * `X`: The testing data
    * `y`: The labels corresponding to the testing data
    * `loss_fn`: Measures of predictions error compared with the labels `y`

            must receive the prediction and the labels in this specific order
    * `is_classification`: Wheter is a classification mode or not

            If it is, is assumed that the `eval_fn` will require the use of `torch.argmax(dim=1)` to be applied on the predictions
    * `eval_fn`: Optional.

            A different function to measure the model current performance

            Must receive the parameters in the Scikit Learn order (that is, labels/y first, then the predictions)

            Must return a torch.Tensor-compatible value

    *** Returns
    * `loss`: the loss value
    * `eval`: the custom evaluation value, None if eval_fn is None
    """

    # Do the Forward Pass
    preds = model(X)

    # Calculate Loss
    loss = loss_fn(preds, y)

    eval = None
    if not eval_fn is None:
        p = preds.argmax(dim=1) if is_classification else preds
        eval = torch.tensor(eval_fn(y, p))

    return loss, eval


def training_loop_batch(
        model: nn.Module,
        data: DataLoader[torch.Tensor],
        loss_fn: nn.Module,
        optimizer: optim.Optimizer,
        device: torch.device,
        eval_fn=None,
        is_classification: bool=False,
    ) -> tuple[Tensor, Tensor]:
    """
    Performs a epoch of model training

    Iterating through all the dataloader in batches

    *** Parameters
    * `data`: The dataloader contaning the data in batches
    * `loss_fn`: Measures of predictions error compared with the labels `y`

            must receive the prediction and the labels in this specific order
    * `optimizer`: The optimizer used to calibrate the model parameters

            must be previously set to work with the model parameter
    * `is_classification`: Wheter is a classification mode or not

            If it is, is assumed that the `eval_fn` will require the use of `torch.argmax(dim=1)` to be applied on the predictions
    * `eval_fn`: Optional.

            A different function to measure the model current performance

            Must receive the parameters in the Scikit Learn order (that is, labels/y first, then the predictions)

            Must return a torch.Tensor-compatible value

    *** Returns
    * `loss`: the loss value
    * `eval`: the custom evaluation value, None if eval_fn is None
    """

    # Sets the model to training mode
    model.train()
    accumulate_loss = torch.tensor(0).float().to(device)
    accumulate_eval = torch.tensor(0).float().to(device)
    size = torch.tensor(len(data)).float().to(device)

    for (X, y) in data:
        X = X.to(device)
        y = y.to(device)
        # performs a step
        loss, eval = train_step(
            model, X, y, loss_fn, optimizer,
            is_classification, eval_fn
        )
        accumulate_loss += loss

        if not eval is None:
            accumulate_eval += eval


    accumulate_loss /= size
    if not eval_fn is None:
        accumulate_eval /= size

    return accumulate_loss, accumulate_eval


def testing_loop_batch(

        model: nn.Module,
        data: DataLoader[torch.Tensor],
        loss_fn: nn.Module,
        device: torch.device,
        eval_fn=None,
        is_classification: bool=False,
    ) -> tuple[Tensor, Tensor]:
    """
    Performs a epoch of model testing

    Iterating through all the dataloader in batches

    *** Parameters
    * `data`: The dataloader contaning the data in batches
    * `loss_fn`: Measures of predictions error compared with the labels `y`

            must receive the prediction and the labels in this specific order
    * `is_classification`: Wheter is a classification mode or not

            If it is, is assumed that the `eval_fn` will require the use of `torch.argmax(dim=1)` to be applied on the predictions
    * `eval_fn`: Optional.

            A different function to measure the model current performance

            Must receive the parameters in the Scikit Learn order (that is, labels/y first, then the predictions)

            Must return a torch.Tensor-compatible value

    *** Returns
    * `loss`: the loss value
    * `eval`: the custom evaluation value, None if eval_fn is None
    """

    # Sets the model to training mode
    model.eval()

    accumulate_loss = torch.tensor(0).float().to(device)
    accumulate_eval = torch.tensor(0).float().to(device)
    size = torch.tensor(len(data)).float().to(device)

    with torch.inference_mode():
        for (X, y) in data:
            X = X.to(device)
            y = y.to(device)
            # performs a step
            loss, eval = test_step(
                model, X, y, loss_fn,
                is_classification, eval_fn
            )
            accumulate_loss += loss

            if not eval is None:
                accumulate_eval += eval

        accumulate_loss /= size
        if not eval_fn is None:
            accumulate_eval /= size

    return accumulate_loss, accumulate_eval


# progress bar
from tqdm import tqdm
# To verify the speed performance
from timeit import default_timer as timer


def print_train_timer(start: float,
                      end: float,
                      device: torch.device,
                      ) -> float:
    """
    prints the difference between start and end
    """
    total_time = end - start
    print(f"Total time on {device}: {total_time:.3f} seconds")
    return total_time


def eval_model(

        model: nn.Module,
        data_loader: DataLoader,
        loss_fn: nn.Module,
        eval_fn=None,
        device: torch.device|str=DEVICE,
        training_time:float=-1.0,
        ) -> dict:
    if type(device) == str:
        device = torch.device(device)
    loss: Tensor = Tensor([0]).to(device)
    eval: Tensor = Tensor([0]).to(device)

    model.eval()
    with torch.inference_mode():
        for X, y in data_loader:
            X = X.to(device)
            y = y.to(device)
            y_pred = model(X)

            loss += loss_fn(y_pred, y)
            if not eval_fn is None:
                eval += eval_fn(
                    y_true=y,
                    y_pred=y_pred.argmax(dim=1)
                )

        loss /= len(data_loader)
        eval /= len(data_loader)
    return {
        "model_name": model.__class__.__name__,
        "model_loss": loss.item(),
        "model_eval (%)": eval.item(),
        "device": str(device),
        "training_time (sec)": training_time,
        }

from torch.utils.tensorboard import SummaryWriter

def create_sum_writer(
    exper_name:str,
    model_name:str,
    details:str=""
) -> SummaryWriter:
    """
    Creates a `torch.utils.tensorboard.SummaryWriter()` instance,
    tracking the specifics of the experiment in the folder location created.

    **All args must be Unix folder-like strings, ideally without spaces or special characters**.

    The resulting log folder will be `runs/timestamp/experiment_name/model_name/details`

    Args:
    ---
    -   `exper_name`: A String containing the experiment name
    -   `model_name`: A String withe the model class/name
    -   `details`: An optional string containing more information

    Returns:
    ---
    -   A SummaryWriter instance whose log_dir is setted to `runs/timestamp/experiment_name/model_name{/details}`
    """
    from datetime import datetime
    import os

    # get current timestamp on reverse order
    timestamp = datetime.now().strftime("%Y-%m-%d")


    log_dir = os.path.join("runs", timestamp, exper_name, model_name)
    if details != "":
        log_dir = os.path.join(log_dir, details)

    print(f"[INFO] Creating a `SummaryWriter` saving at `{log_dir}`")

    return SummaryWriter(log_dir=log_dir)


def train_model(
        model: nn.Module,
        train_data: DataLoader[torch.Tensor],
        test_data: DataLoader[torch.Tensor],
        loss_fn: nn.Module,
        optimizer,
        N_EPOCHS: int,
        RND_SEED: int|None=None,
        eval_fn=None,
        is_classification: bool=False,
        verbose:int=0,
        experiment_name:str="",
    ) -> tuple[dict, dict]:
    """
    Executes a full model training
    Iterating through all the dataloader in batches

    *** Parameters
    * `model`: The neural network module to be trained
    * `train_data`: The dataloader contaning the training data in batches
    * `test_data`: The dataloader contaning the test data in batches
    * `loss_fn`: Measures of predictions error compared with the labels `y`
        must receive the prediction and the labels in this specific order
    * `optimizer`: The optimizer used to calibrate the model parameters
    * `lr`: Learning rate to be passed to the optimizer
    * `N_EPOCHS`: Number of training epochs
    * `RND_SEED`: Value for torch.manual_seed
    * `eval_fn`: Optional.
        A different function to measure the model current performance
        Must receive the parameters in the Scikit Learn order (that is, labels/y first, then the predictions)
        Must return a torch.Tensor-compatible value
    * `is_classification`: Wheter is a classification mode or not
        If it is, is assumed that the `eval_fn` will require the use of `torch.argmax(dim=1)` to be applied on the predictions
    * `verbose`: Determines the amount of printing done through training. 0 is none, 1 or more is for each epoch.
    * `experiment_name`: An identifier for the experiment


    Returns:
    * `train_results`: A dictionary with the results achieved by the model on each training epoch.
        {
            "train_loss": [tensor(epoch1), tensor(epoch2), ..., tensor(N_EPOCHS)],
            "test_loss":  [tensor(epoch1), tensor(epoch2), ..., tensor(N_EPOCHS)],
            "train_eval": [tensor(epoch1), tensor(epoch2), ..., tensor(N_EPOCHS)],
            "test_eval":  [tensor(epoch1), tensor(epoch2), ..., tensor(N_EPOCHS)],
        }
    * `model_results`: A dictionary with the results of the fully trained model.
        {
            "model_name": str,
            "model_loss": float,
            "model_eval (%)": float,
            "device": str,
            "training_time (sec)": str,
        }
    """

    if not train_data:
        return {}, {}
    if not RND_SEED is None:
        torch.manual_seed(RND_SEED)
        torch.cuda.manual_seed(RND_SEED)

    device = next(model.parameters()).device

    # writer for experiment treacking
    writer = create_sum_writer(
        exper_name=experiment_name,
        model_name=model.__class__.__name__,
        details=f"Epochs-{N_EPOCHS}___Loss_fn-{loss_fn.__class__.__name__}___Optmizer-{optimizer.__class__.__name__}___Random_Seed-{RND_SEED}"
    )

    # Create saving dictionary
    train_results = {
        "train_loss": [],
        "test_loss": [],
        "train_eval": [],
        "test_eval": [],
    }

    # Start counting the time
    start = timer()

    for ep in tqdm(range(1, N_EPOCHS+1)):
        train_loss, train_eval = training_loop_batch(
            model,
            train_data,
            loss_fn,
            optimizer,
            device,
            eval_fn,
            is_classification
        )
        test_loss, test_eval = testing_loop_batch(
            model,
            test_data,
            loss_fn,
            device,
            eval_fn,
            is_classification,
        )

        if verbose > 0:
            print(f"Epoch: {ep}")
            print(f" - Train Loss: {train_loss:.4f}")
            print(f" - Train Eval: {(train_eval if train_eval else 0.0):.2f}%")
            print(f" - Test Loss:  {test_loss:.4f}")
            print(f" - Test Eval: {(test_eval if test_eval else 0.0):.2f}%")

        # Store on results dictionary
        train_results["train_loss"].append(train_loss.cpu().detach())
        train_results["train_eval"].append(train_eval.cpu().detach() if train_eval else torch.tensor(0))
        train_results["test_loss"].append(test_loss.cpu().detach())
        train_results["test_eval"].append(test_eval.cpu().detach() if train_eval else torch.tensor(0))

        # Add results to SummaryWriter
        writer.add_scalars(
            main_tag="Loss",
            tag_scalar_dict={
                "train_loss": train_loss,
                "test_loss": test_loss},
            global_step=ep
        )
        writer.add_scalars(
            main_tag="Eval",
            tag_scalar_dict={
                "test_acc": test_eval,
            },
            global_step=ep
        )

        if verbose > 1:
            rnd = None
            for x, _ in train_data:
                rnd = torch.randn_like(x).to(device)

            writer.add_graph(
                model=model,
                input_to_model=rnd,
            )

        # Close the writer
        writer.close()

    training_time = print_train_timer(
        start,
        timer(),
        device,
    )

    model_results = eval_model(
        model,
        test_data,
        loss_fn,
        eval_fn,
        device,
        training_time,
    )

    return train_results, model_results