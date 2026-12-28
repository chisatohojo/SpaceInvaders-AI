from argparse import ArgumentParser
from phase20.__main__ import exclusive,run_all
from . import WORK


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("command",choices=("train","resume","evaluate"))
    with exclusive(WORK):
        run_all(parser.parse_args().command,16,"cpu",phase25=True)
