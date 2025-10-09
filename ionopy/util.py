import torch

def mae_loss(output, target):
    """
    Mean Absolute Error loss function.
    
    Args:
        output (torch.Tensor): The predicted output tensor.
        target (torch.Tensor): The ground truth target tensor.
        
    Returns:
        torch.Tensor: The computed MAE loss.
    """
    return torch.mean(torch.abs(output - target))
