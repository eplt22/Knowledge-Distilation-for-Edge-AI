import sys
import torch

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("CUDA διαθέσιμη;", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))

# Ο πραγματικός έλεγχος: να τρέξει όντως υπολογισμός στην GPU (το κρίσιμο για Blackwell)
x = torch.randn(2000, 2000, device="cuda")
y = x @ x          # πολλαπλασιασμός πινάκων πάνω στην GPU
torch.cuda.synchronize()
print("Άθροισμα αποτελέσματος:", y.sum().item())
print("\n✅ Όλα δουλεύουν — GPU + PyTorch εντάξει.")