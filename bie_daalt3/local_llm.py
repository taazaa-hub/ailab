import json
import re
import uuid

import torch
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from transformers import AutoModelForCausalLM, AutoTokenizer

TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


class LocalChatModel(BaseChatModel):
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_new_tokens: int = 300
    tokenizer: object = None
    model: object = None

    def model_post_init(self, context):
        super().model_post_init(context)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=torch.bfloat16)

    @property
    def _llm_type(self):
        return "local-transformers"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[convert_to_openai_tool(tool) for tool in tools])

    def _convert(self, message):
        if isinstance(message, SystemMessage):
            return {"role": "system", "content": message.content}
        if isinstance(message, HumanMessage):
            return {"role": "user", "content": message.content}
        if isinstance(message, ToolMessage):
            return {"role": "tool", "name": message.name, "content": message.content}
        calls = [{"type": "function", "function": {"name": c["name"], "arguments": c["args"]}} for c in message.tool_calls]
        return {"role": "assistant", "content": message.content, "tool_calls": calls}

    def _generate(self, messages, stop=None, run_manager=None, tools=None, **kwargs):
        prompt = self.tokenizer.apply_chat_template(
            [self._convert(m) for m in messages], tools=tools, add_generation_prompt=True, tokenize=False)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                         temperature=None, top_p=None, top_k=None)
        text = self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        calls = []
        for block in TOOL_CALL.findall(text):
            try:
                call = json.loads(block)
                calls.append({"name": call["name"], "args": call.get("arguments", {}), "id": uuid.uuid4().hex})
            except (json.JSONDecodeError, KeyError):
                continue
        message = AIMessage(content=TOOL_CALL.sub("", text).strip(), tool_calls=calls)
        return ChatResult(generations=[ChatGeneration(message=message)])
