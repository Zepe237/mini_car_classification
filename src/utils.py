import torch

def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    return (correct / len(y_pred)) * 100


def train_step(model, dataloader, loss_fn, optimizer):
    model.train()
    train_loss, train_acc = 0, 0

    for X, y in dataloader:
        y_pred = model(X)
        loss = loss_fn(y_pred, y)

        train_loss += loss.item()
        train_acc += accuracy_fn(y, y_pred.argmax(dim=1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    train_loss /= len(dataloader)
    train_acc /= len(dataloader)

    return train_loss, train_acc


def test_step(model, dataloader, loss_fn):
    model.eval()
    test_loss, test_acc = 0, 0

    with torch.inference_mode():
        for X, y in dataloader:
            y_pred = model(X)
            loss = loss_fn(y_pred, y)

            test_loss += loss.item()
            test_acc += accuracy_fn(y, y_pred.argmax(dim=1))

    test_loss /= len(dataloader)
    test_acc /= len(dataloader)

    return test_loss, test_acc

# torch.manual_seed(42)
def eval_model(model:torch.nn.Module, data_loader:torch.utils.data.DataLoader, loss_fn: torch.nn.Module, accuracy_fn):
    # return a dictionary containing the results of model predicting on data loader.
    loss, acc =0, 0
    model.eval()
    with torch.inference_mode():
        for X, y in data_loader:
            # make predictions
            y_pred = model(X)

            # Accumulate loss and acc per batches
            loss+= loss_fn(y_pred, y)
            acc += accuracy_fn(y_true = y, y_pred= y_pred.argmax(dim=1))

            # Scale loss and acc to find the average loss/acc per batches

        loss /= len(data_loader)
        acc /= len(data_loader)
    return{
        "model_name": model.__class__.__name__, # this only works when the model was created with a class 
        "model_loss": loss.item(),
        "model_acc":acc
    }

def make_prediction(
        model:torch.nn.Module, 
        data:list
    ):
    model.eval()
    pred_probs = []
    with torch.inference_mode():
        for sample in data:
            sample = torch.unsqueeze(sample, dim=0)
            pred_logit = model(sample)
            #probability
            pred_prob = torch.softmax(pred_logit.squeeze(), dim=0)
            pred_probs.append(pred_prob)
    return torch.stack(pred_probs)
