import phase25
from phase20.__main__ import exclusive
from phase24.post import main

if __name__=="__main__":
    with exclusive(phase25.WORK):
        main(phase25)
