from llama_cpp import Llama
from csv import DictWriter, DictReader
from math import e

pkmn = []
ycomb = []

with open("pokemon.txt", "rt") as f:
    pkmn = f.read().strip().splitlines()

with open("ycomb.txt", "rt") as f:
    ycomb = f.read().strip().splitlines()

llm = Llama.from_pretrained(
    repo_id="unsloth/Llama-3.2-3B-Instruct-GGUF",
    filename="Llama-3.2-3B-Instruct-F16.gguf",
    logits_all=True,
    verbose=False,
)

PROMPT_TEMPLATE = """<|start_header_id|>system<|end_header_id|>

You are an AI assistant with vague knowledge of Pokémon and tech startups. You know that Pokémon names are usually animal related and sometimes involve types like water, electricity, fire, and plants. You know that startup names usually involve trendy programming, science, software, industry, top level domains, and technological terms.<|eot_id|><|start_header_id|>user<|end_header_id|>

Does "{item}" sound like a Pokémon or a tech startup? Only respond with one of: "Pokémon" or "Tech Startup".<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""


with open("results.csv", "wt") as f:
    wr = DictWriter(f, ["Name", "Pokémon", "Tech Startup", "Pokémon (Normalized)", "Tech Startup (Normalized)"])
    wr.writeheader()
    for item in pkmn + ycomb:
        r = llm(PROMPT_TEMPLATE.format(item=item), logprobs=10, max_tokens=1)
        print("===", item, "===")
        counts = {
            "Pokémon": 0,
            "Tech Startup": 0,
        }
        for token, lp in r['choices'][0]['logprobs']['top_logprobs'][0].items():
            for category in counts:
                if category.startswith(token):
                    counts[category] += e**lp
                    continue
        for k, v in counts.items():
            print(k, v)
        total = sum(counts.values())
        for k in counts:
            counts[k] = float(counts[k])
        for k in list(counts):
            counts[k + " (Normalized)"] = counts[k] / total
        counts["Name"] = item
        counts["Name"] = item
        wr.writerow(counts)
        f.flush()
