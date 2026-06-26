"""
Convenience entry point. Delegates to main.py so the pipeline can be
launched either as:
    python loan_fairness.py
or:
    python main.py
"""

from main import main

if __name__ == "__main__":
    main()
