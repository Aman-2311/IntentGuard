import torch

x =torch.tensor([
     [0.8, 0.6, 0.0, 0.0],
    [0.0, 0.2, 0.9, 0.0]
])

print(x)
print("shape",x.shape)
print("dimension",x.ndim)
print("datatype",x.dtype)
print("device",x.device)

weights = torch.tensor([2.0, 1.0, -1.0, -0.5])
bias =0.1

output = x @ weights +bias

print("output",output)
print("activate output: ", torch.relu(output))


w =torch.tensor(2.0,requires_grad=True)

prediction = w*3

loss =(prediction-10)**2

loss.backward()

print("prediction:",prediction.item())
print("loss",loss.item())
print("gradent",w.grad.item())