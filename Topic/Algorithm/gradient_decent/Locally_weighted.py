import numpy as np


def linear_f(x,theta,b):
    #Multivariate linear function
    #return vector of y predict
    #[y1,y2,y4] = #[x1w1 +b ,x2w2+b,x3w3+b..]

    return x @ theta + b

def mse_loss(x,y,theta,b):
    #loss per sample
    #return loss vector
    y_pred = linear_f(x,theta,b)
    return 0.5 * (y - y_pred) ** 2


def grad_w_mse(x,y,w,b):

    return (linear_f(x,w,b)-y) * x

def grad_b_mse(x,y,w,b):

    return (linear_f(x,w,b)-y) * 1


def Locally_Weighted_Regression(x,y,learning_rate,batch_size,epochs,seed = None,grad_reduce="mean", tau = 1.0):

    #N,D = x.shape
    b = 0.0

    theta = np.zeros(x.shape[1])
    rng = np.random.default_rng(seed)


    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).ravel()


    history = {'theta': [theta], 'b': [b], 'loss': [np.mean(mse_loss(x,y,theta,b))]}

    for epoch in range(epochs):

        idx = rng.permutation(x.shape[0])

        for start in range(0,x.shape[0],batch_size):
            batch = idx[start:start+batch_size]

            dw,db = np.zeros(x.shape[1]),0.0

            for j in batch :
                # Compute the weights for the current point
                weights = np.exp(-np.sum((x - x[j])**2, axis=1) / (2 * tau**2))
                weights /= np.sum(weights)

                # Compute the weighted gradients
                dw += weights[j] * grad_w_mse(x[j:j+1], y[j:j+1], theta, b)
                db += weights[j] * grad_b_mse(x[j:j+1], y[j:j+1], theta, b)

            if grad_reduce == "mean":
                dw /= len(batch)
                db /= len(batch)

            theta -= learning_rate * dw
            b -= learning_rate * db

    return theta, b, history

def predict(x,x_predict, theta, b,tau):

    weight = np.exp(-np.sum((x - x_predict)**2, axis=1) / (2 * tau**2))

    return weight @ linear_f(x_predict, theta, b)
