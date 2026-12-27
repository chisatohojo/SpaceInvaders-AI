from .common import RESULT, Progress, usage, save


def main(device="cpu"):
    p = Progress()
    import torch
    from .train import train
    if device=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        print(torch.cuda.get_device_name(),flush=True)
    rows = []
    for n in (4,16):
        p.write(force=True,task=f"事前測定  {device.upper()}   {n} 並列",seed=19000000,run="D0",unit_done=0,unit_total=60)
        result = train("D0-test",19000000,n,p,benchmark_s=60,device=device)
        result.update(device=device,torch=torch.__version__)
        if device=="cuda":
            result.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                          vram_peak_mib=torch.cuda.max_memory_allocated()/2**20)
            torch.cuda.reset_peak_memory_stats()
        result.update(usage(p.samples))
        rows.append(result)
        print(result, flush=True)
        save(RESULT/f"benchmark-{device}.json",rows)
    p.write(force=True,state="完了",task="事前測定完了",unit_done=60)


if __name__ == "__main__":
    main()
