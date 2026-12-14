from duel.react import *
if __name__=='__main__':
    columns()
    torch.set_num_threads(1)
    for spec in sys.argv[3:]:gauntlet(spec,int(sys.argv[1]),int(sys.argv[2]))
