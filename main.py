import train

run_name = "test"
config = {
    #random
    "seed" : 0,
    #data
    "num_train" : 1000,
    "num_test" : 200,
    "n_data" : 256,
    "n_train" : 64,
    "nu" : 0.1,
    "t_final" : 1.0,
    "dt" : 1e-4,
    #model
    "modes" : 16,
    "width" : 32,
    "depth" : 4,
    #training
    "batch_size" : 20, 
    "epochs" : 300,
    "lr" : 1e-3,
    "lr_cos_decay" : True
}

if __name__ == "__main__":
    train.start_train(run_name, config)
    print("Finish!!!!!!!!")
