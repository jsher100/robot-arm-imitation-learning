"""Open-loop check: compare a policy's actions with the demo's on frames from its own training data.
Usage: python scripts/openloop_check.py CHECKPOINT_DIR DATASET_ROOT [REPO_ID]
"""
import sys, torch, numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
ckpt=sys.argv[1]
root=sys.argv[2]
repo_id=sys.argv[3] if len(sys.argv)>3 else "local/libero_object_scripted"
ds=LeRobotDataset(repo_id, root=root)
pol=ACTPolicy.from_pretrained(ckpt); pol.eval()
pre,post=make_pre_post_processors(pol.config, pretrained_path=ckpt)
errs=[];gt_all=[];pr_all=[]
for i in list(range(0,200,20)):
    item=ds[i]
    batch={k:(v.unsqueeze(0) if torch.is_tensor(v) else v) for k,v in item.items() if k.startswith("observation") or k=="task"}
    batch=pre(batch)
    with torch.no_grad():
        pol.reset(); a=pol.select_action(batch)
    a=post(a).squeeze(0).numpy()
    gt=item["action"].numpy()
    gt_all.append(gt); pr_all.append(a)
    print(i, np.round(gt,2), np.round(a,2))
gt_all=np.array(gt_all); pr_all=np.array(pr_all)
print("mean abs err per dim", np.round(np.abs(gt_all-pr_all).mean(0),3))
print("action std per dim in data", np.round(gt_all.std(0),3))
