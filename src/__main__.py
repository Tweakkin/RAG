import fire

from main import index, search, search_dataset


if __name__ == "__main__":
    fire.Fire({"index": index, "search": search, "search_dataset": search_dataset})
