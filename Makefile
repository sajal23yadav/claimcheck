HOME_DIR ?= work
N_FIXTURES ?= 200
N_ARTICLES ?= 2000

.PHONY: help install fixtures data build claims train eval demo serve test lint clean reproduce

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-12s %s\n",$$1,$$2}'

install:  ## install dependencies
	pip install -r requirements.txt

fixtures:  ## synthetic corpus, no network needed
	python -m claimcheck --home $(HOME_DIR) fixtures --n $(N_FIXTURES)

data:  ## download real articles from the PMC Open Access Subset
	python -m claimcheck --home $(HOME_DIR) fetch --limit $(N_ARTICLES)

build:  ## parse, chunk and index
	python -m claimcheck --home $(HOME_DIR) build

claims:  ## generate the labelled claim set
	python -m claimcheck --home $(HOME_DIR) claims --n 60

train:  ## fit the reranker and the entailment classifier
	python -m claimcheck --home $(HOME_DIR) train

eval:  ## score retrieval and every backend on held-out articles
	python -m claimcheck --home $(HOME_DIR) eval --backends rules,torch

demo: fixtures build claims train eval  ## everything, offline, in one command

reproduce: demo  ## demo + write the log committed in results/
	@echo "see $(HOME_DIR)/reports/eval.json"

serve:  ## run the API on http://127.0.0.1:8000
	python -m claimcheck --home $(HOME_DIR) serve

test:  ## run the test suite
	python -m pytest tests -q

lint:
	ruff check .

clean:
	rm -rf $(HOME_DIR) .pytest_cache **/__pycache__
