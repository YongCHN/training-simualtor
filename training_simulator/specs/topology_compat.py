def unused_gpus(num_gpus: int, used_world_size: int) -> int:
    if used_world_size <= 0:
        return num_gpus
    return num_gpus - (num_gpus // used_world_size) * used_world_size
