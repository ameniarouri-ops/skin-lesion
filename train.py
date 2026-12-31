"""Train an educational binary classifier on a prepared ISIC-style folder."""
import argparse
from pathlib import Path
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T
from core import split_by_group, sens_spec
from data_utils import load_rows
NORM=T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
EVAL=T.Compose([T.Resize((224,224)),T.ToTensor(),NORM])
TRAIN=T.Compose([T.RandomResizedCrop(224,scale=(0.75,1.0)),T.RandomHorizontalFlip(),T.RandomVerticalFlip(),T.ToTensor(),NORM])
class Lesions(Dataset):
    def __init__(self,rows,tf): self.rows,self.tf=rows,tf
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        path,label,_=self.rows[i]
        with Image.open(path) as im: x=self.tf(im.convert("RGB"))
        return x,float(label)
def build(pretrained=False):
    weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model=models.efficientnet_b0(weights=weights)
    model.classifier[1]=nn.Linear(model.classifier[1].in_features,1)
    return model
def predict(model,loader,device):
    model.eval(); labels=[]; scores=[]
    with torch.no_grad():
        for x,y in loader:
            scores.extend(torch.sigmoid(model(x.to(device))).flatten().cpu().tolist())
            labels.extend(y.int().tolist())
    return labels,scores
def main():
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path); p.add_argument("--epochs",type=int,default=8); p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--pretrained",action="store_true",help="Use ImageNet weights; downloads if not cached")
    p.add_argument("--output",type=Path,default=Path("model.pt")); args=p.parse_args()
    torch.manual_seed(42); device="cuda" if torch.cuda.is_available() else "cpu"
    rows=load_rows(args.data); train,val,test=split_by_group(rows)
    if not train or not val or not test: raise SystemExit("Split produced an empty partition; add more patient/lesion groups.")
    print(f"Split: train={len(train)}, validation={len(val)}, test={len(test)} (group-disjoint)")
    loaders=[DataLoader(Lesions(train,TRAIN),args.batch_size,shuffle=True),DataLoader(Lesions(val,EVAL),args.batch_size),DataLoader(Lesions(test,EVAL),args.batch_size)]
    model=build(args.pretrained).to(device); positives=sum(r[1] for r in train)
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(train)-positives)/max(positives,1),device=device))
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4); best=-1.0
    for epoch in range(args.epochs):
        model.train(); losses=[]
        for x,y in loaders[0]:
            opt.zero_grad(); loss=loss_fn(model(x.to(device)).flatten(),y.to(device)); loss.backward(); opt.step(); losses.append(loss.item())
        labels,scores=predict(model,loaders[1],device)
        auc=roc_auc_score(labels,scores) if len(set(labels))==2 else float("nan")
        print(f"epoch {epoch+1}/{args.epochs} loss={sum(losses)/len(losses):.4f} val_auc={auc:.4f}")
        if auc==auc and auc>best: best=auc; torch.save(model.state_dict(),args.output)
    if best<0: raise SystemExit("Could not select a model: validation set needs both classes. Check dataset balance and split.")
    model.load_state_dict(torch.load(args.output,map_location=device,weights_only=True))
    labels,scores=predict(model,loaders[2],device); auc=roc_auc_score(labels,scores) if len(set(labels))==2 else float("nan")
    ap=average_precision_score(labels,scores) if sum(labels)>0 else float("nan")
    sens,spec=sens_spec(labels,scores)
    print(f"HELD-OUT TEST: AUC={auc:.4f} AP={ap:.4f} sensitivity={sens:.4f} specificity={spec:.4f}")
    print("These are dataset-specific research metrics, not clinical performance estimates.")
if __name__=="__main__": main()
