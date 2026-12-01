from openai import OpenAI
from .Model import Model


class GPT(Model):
    def __init__(self, config):
        super().__init__(config)
        api_keys = config["api_key_info"]["api_keys"]
        api_pos = int(config["api_key_info"]["api_key_use"])
        assert (0 <= api_pos < len(api_keys)), "Please enter a valid API key to use"
        self.max_output_tokens = int(config["params"]["max_output_tokens"])
        self.client = OpenAI(api_key=api_keys[api_pos])

    def to(self, device):
        pass

    def query(self, msg, max_output_tokens=None, return_dict=False):
        try:
            completion = self.client.chat.completions.create(
                model=self.name,
                temperature=self.temperature,
                max_tokens=self.max_output_tokens if max_output_tokens is None else max_output_tokens,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": msg}
                ],
            )
            message = completion.choices[0].message
            response = message.content

            # M1: do not drop the reasoning trace (DeepSeek-R1 style fields).
            trace = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)

        except Exception as e:
            print(e)
            response = ""
            trace = None

        if return_dict:
            usage = getattr(completion, "usage", None) if "completion" in locals() else None
            return {"answer": response or "", "trace": trace, "usage": getattr(usage, "model_dump", lambda: {})()}
        return response
