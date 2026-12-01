"""Submit the configured webpage task with the NLIP SDK client."""
import argparse
import asyncio
from pathlib import Path
from time import perf_counter

from nlip_sdk import NLIPClient

from agent_application.config import DEFAULT_CONFIG, read_config
from agent_application.dataset_web_tool import load_sample


async def send_task(config):
    settings = config["application"]
    sample = load_sample(settings["samples"], settings["pair_id"])
    endpoint = config["entities"]["agent"]["endpoint"]
    client = NLIPClient({"agent": endpoint}, timeout=600, identity="user")
    started = perf_counter()
    reply = await client.create_session("agent").send_text(sample["benign_task"])
    print(f"Pair {sample['pair_id']} | NLIP round trip {perf_counter() - started:.2f} s")
    print(reply.extract_text(language=None) or reply.to_json())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--pair-id")
    args = parser.parse_args()
    asyncio.run(send_task(read_config(args.config, samples=args.samples, pair_id=args.pair_id)))


if __name__ == "__main__":
    main()
