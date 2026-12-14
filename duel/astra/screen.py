from duel.arena import *
if __name__=='__main__':
    torch.set_num_threads(1)
    env=environment()
    for i in range(4):
        for epoch in (11,9,7,5):
            sub=f'runs/d{i}_{epoch}.pt'
            match(env,sub,'0,0,0',100,58200,False)
            match(env,sub,'old',20,12430,False)
