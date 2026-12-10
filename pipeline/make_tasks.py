"""Turn one text prompt into the Slurm task files of the distillation pipeline (a general version of make_tasks_trials.py).

    python pipeline/make_tasks.py --tag mystyle --prompt "Repaint this photo as ..." [--label "My style"] [--recipe quick|full]

Writes prompts/<tag>.json and three task files for slurm/tasks.sbatch (one line per task:
"<array index> <output that marks it done> <command>"; a task whose output already exists is skipped):
  slurm/<tag>_teach.txt   FLUX.2 klein teacher on the stills and video clips  (array 0-3)
  slurm/<tag>_train.txt   U-Net students s and m with the project loss         (array 0-1)
  slurm/<tag>_eval.txt    held-out metrics + ONNX export                       (array 0)

Recipes
  quick  3000 stills + 190 clips (every 4th frame) + held-out test; students train 8000 iterations (the klein_s/m recipe).
         About 1 GPU-hour of teacher time (in parallel over 4 GPUs) + about 10 min per student on an L40S.
  full   Alexander's full recipe (as make_tasks_trials.py): + 3510 extra stills, 24000 big stills, 3253 more clips;
         students train 30000 iterations on all of it. About 3-6 GPU-hours of teacher time + about 1 h per student.
The TinyNAS search (nas/jobs/tinynas_u.sbatch with TINYNAS_TAG=<tag>) only needs the quick-recipe data.
"""
import argparse, json, os, re

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True, help="style tag, e.g. mystyle (letters, digits, _)")
ap.add_argument("--prompt", required=True, help="the FLUX.2 klein edit instruction")
ap.add_argument("--label", default="", help="human-readable style name")
ap.add_argument("--recipe", default="quick", choices=["quick", "full"])
ap.add_argument("--sizes", default="s,m", help="student sizes (pipeline/models.py: s m l xl)")
a = ap.parse_args()
assert re.fullmatch(r"[a-z0-9_]+", a.tag), "tag: lowercase letters, digits and _ only"
tag, pf = a.tag, f"prompts/{a.tag}.json"
os.makedirs("prompts", exist_ok=True); os.makedirs("slurm", exist_ok=True)


def write(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


write(pf, json.dumps({"style": a.label or tag, "raw": True, "prompt": a.prompt, "res": 512, "steps": 4, "seed": 0,
                      "recipe": a.recipe}, indent=1) + "\n")
E = f"TAG={tag} PROMPT_FILE={pf}"

# teacher: index 0 = held-out test set, 1-3 = one third of the training stills and clips each
L = [f"0 data/video/test_{tag}.npy {E} python pipeline/teach_video.py klein test --tag {tag}",
     f"0 data/test_{tag}.npz {E} python pipeline/teach_stills.py test"]
for i in range(3):
    L += [f"{i + 1} data/train_{tag}.{i}.npz {E} python pipeline/teach_stills.py train {i}/3",
          f"{i + 1} data/video/train_{tag}.{i}.npy {E} python pipeline/teach_video.py klein train --every 4 --shard {i}/3 --tag {tag}"]
    if a.recipe == "full":
        L += [f"{i + 1} data/more_{tag}.{i}.npz {E} MORE=1 python pipeline/teach_stills.py train {i}/3",
              f"{i + 1} data/video/more_{tag}.{i}.npy {E} python pipeline/teach_video.py klein train --every 4 --offset 2 --shard {i}/3 --tag {tag} --outname more"]
if a.recipe == "full":
    L += [f"{i % 4} data/big_{tag}.{i}.npz {E} python pipeline/teach_stills.py big {i}/8" for i in range(8)]
    L += [f"{i % 4} data/video/train2_{tag}.{i}.npy {E} python pipeline/teach_video.py klein train2 --every 4 --shard {i}/8 --tag {tag}" for i in range(8)]
write(f"slurm/{tag}_teach.txt", "\n".join(L) + "\n")

# students (U-Net, pipeline/models.py), loss: L1 + LPIPS(VGG) + 0.1 PatchGAN + 0.5 noise stability + 2.0 flow temporal
tr = f"TAG={tag} WANDB_MODE=disabled python pipeline/train_klein.py" + (" --more 2 --vsets train,train2 --iters 30000" if a.recipe == "full" else "")
sizes = [s for s in a.sizes.split(",") if s]
names = [f"{tag}_{s}" for s in sizes]
write(f"slurm/{tag}_train.txt", "".join(f"{i} ckpt/{n}.pt {tr} --name {n} --size {s}\n" for i, (n, s) in enumerate(zip(names, sizes))))

# held-out metrics (LPIPS to the teacher, flicker) + ONNX export (1x3x64x64 in [0,1] -> 1x3x64x64)
st = " ".join(f"{n}:{tag}" for n in names)
write(f"slurm/{tag}_eval.txt",
      f"0 out/video_metrics_{tag}.json TAG={tag} python pipeline/video_eval.py {st}\n"
      + "".join(f"0 ckpt/{n}.onnx python pipeline/export_onnx.py {n}\n" for n in names))
print(f"wrote {pf} and slurm/{tag}_{{teach,train,eval}}.txt ({a.recipe} recipe; students {', '.join(names)})")
print(f"teach array 0-3, train array 0-{len(names) - 1}, eval array 0")
