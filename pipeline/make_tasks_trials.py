"""Full klein distillation recipe (same as cyber/synthwave) for raw prompts picked from prompt trials.
Writes prompts/<t>.json and slurm/<t>_{teach,teach2,train2,eval}.txt for slurm/tasks.sbatch; TAG=<t>."""
import json, sys
PICK = {"rhead": ("prompts/trials/trial7.json", "rhead_grey"), "neon": ("prompts/trials/trial7.json", "neon2"),
        "stick_black": ("prompts/trials/trial8.json", "stick_black"), "stick_red": ("prompts/trials/trial8.json", "stick_red"), "stick_colour": ("prompts/trials/trial8.json", "stick_colour"),
        **{k: ("prompts/trials/trial9.json", k) for k in ("reef_cartoon", "zoo_heads", "smiski_keep", "smiski_dark", "smiski_flat", "neonall_fill")}}
CLEAN = {"stick_black", "stick_red", "stick_colour"}   # students train on clean_people.py targets (TAG <t>_clean): no person -> white
for t in (sys.argv[1:] or PICK):
    src, key = PICK[t]; lab, prompt = json.load(open(src))[key][:2]; tag = t; pf = f"prompts/{tag}.json"
    json.dump({"style": lab, "raw": True, "prompt": prompt, "res": 512, "steps": 4, "seed": 0, "saved": f"2026-11-28 ({src} {key})"}, open(pf + ".tmp", "w"), indent=1)
    import os; os.replace(pf + ".tmp", pf)
    E = f"TAG={tag} PROMPT_FILE={pf}"
    L = [f"0 data/video/test_{tag}.npy {E} python pipeline/teach_video.py klein test --tag {tag}", f"0 data/test_{tag}.npz {E} python pipeline/teach_stills.py test"]
    for i in range(3):
        L += [f"0 data/video/train_{tag}.{i}.npy {E} python pipeline/teach_video.py klein train --every 4 --shard {i}/3 --tag {tag}",
              f"0 data/video/more_{tag}.{i}.npy {E} python pipeline/teach_video.py klein train --every 4 --offset 2 --shard {i}/3 --tag {tag} --outname more",
              f"1 data/train_{tag}.{i}.npz {E} python pipeline/teach_stills.py train {i}/3", f"1 data/more_{tag}.{i}.npz {E} MORE=1 python pipeline/teach_stills.py train {i}/3"]
    L += [f"{2+i} data/big_{tag}.{i}.npz {E} python pipeline/teach_stills.py big {i}/8" for i in range(8)]
    open(f"slurm/{t}_teach.txt", "w").write("\n".join(L) + "\n")
    open(f"slurm/{t}_teach2.txt", "w").write("".join(f"{i+1} data/video/train2_{tag}.{i}.npy {E} python pipeline/teach_video.py klein train2 --every 4 --shard {i}/8 --tag {tag}\n" for i in range(8)))
    st_tag = tag + "_clean" if t in CLEAN else tag
    tr = f"TAG={st_tag} python pipeline/train_klein.py --more 2 --vsets train,train2 --iters 30000"
    T = [f"0 ckpt/{tag}_s.pt {tr} --name {tag}_s --size s", f"0 ckpt/{tag}_m.pt {tr} --name {tag}_m --size m", f"1 ckpt/{tag}_l.pt {tr} --name {tag}_l --size l",
         f"2 ckpt/{tag}_xl.pt {tr} --name {tag}_xl --size xl --lr 1e-3", f"3 ckpt/{tag}_deep_l.pt {tr} --name {tag}_deep_l --arch deep --size l --lr 1e-3"]
    pre = "".join(f"{i} none bash slurm/check_teach.sh {t}\n" for i in range(4))
    if t in CLEAN: pre += "".join(f"{i} data/person_boxes.npz python person_boxes.py\n{i} out/clean_{st_tag}.done python clean_people.py {tag} {st_tag}\n" for i in range(4))
    open(f"slurm/{t}_train2.txt", "w").write(pre + "\n".join(T) + "\n")
    names = [x.split("--name ")[1].split()[0] for x in T]; nl = " ".join(names); st = " ".join(n + ":" + st_tag for n in names)
    open(f"slurm/{t}_eval.txt", "w").write(f"0 out/video_metrics_{t}.json TAG={st_tag} python pipeline/video_eval.py {st}" + (f" && mv out/video_metrics_{st_tag}.json out/video_metrics_{t}.json" if st_tag != t else "") + "\n"
                                             f"0 ckpt/{names[-1]}.onnx for n in {nl}; do python pipeline/export_onnx.py $n; done\n")
    print("ok", t, tag)
