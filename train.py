def train(model,optimizer,loss_func,loader,epochs,device):
    model.to(device)
    history = {"loss": [], "acc": []}    

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
    
    
        for X,y in loader:
            X.to(device)
            y.to(device)
            optimizer.zero_grad()
            logits=model(X)
            loss=loss_func(logits,y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * X.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    history["loss"].append(epoch_loss)
    history["acc"].append(epoch_acc)
    print(f"epoch {epoch+1}/{epochs} loss {epoch_loss:.4f} acc {epoch_acc:.2f}%")

    return history
        
    