import gc

import comfy.model_management as mm
from server import PromptServer

from .common import QWEN_TE_STORAGE


class QwenTE_ClearCache:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "任意内容": ("*",),
                "清除缓存": ("BOOLEAN", {"default": True}),
                "清除模型": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("*",)
    FUNCTION = "clear_cache"
    CATEGORY = "QwenTE"
    DESCRIPTION = (
        "透传任意内容，并立即卸载 QwenTE llama.cpp 模型。\n"
        "- 清除模型：立即释放 ComfyUI 管理的模型并清理显存。\n"
        "- 清除缓存：立即清理显存，并在本轮执行后重置执行/节点缓存。"
    )

    def clear_cache(self, 任意内容, 清除缓存, 清除模型):
        QWEN_TE_STORAGE.clean()
        prompt_queue = PromptServer.instance.prompt_queue
        if 清除模型:
            mm.unload_all_models()
            prompt_queue.set_flag("unload_models", True)
        if 清除缓存:
            prompt_queue.set_flag("free_memory", True)
        if 清除模型 or 清除缓存:
            gc.collect()
            mm.soft_empty_cache()
        return (任意内容,)


NODE_CLASS_MAPPINGS = {
    "QwenTE_ClearCache": QwenTE_ClearCache,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QwenTE_ClearCache": "QwenTE 清理缓存",
}
