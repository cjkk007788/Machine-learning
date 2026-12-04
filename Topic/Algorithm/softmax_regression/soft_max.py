import numpy as np
import matplotlib.pyplot as plt



np.random.seed(0)

def softmax(z):

    exp_z = np.exp(z - np.max(z))
    return exp_z / np.sum(exp_z)


def train(X, labels, K, lr=0.1, epochs=500):

    #N is number of data
    #D is feature
    
    N,D = X.shape

    theta = np.zeros((K,D))
    b = np.zeros(K)
    # Y is N x K (One hot in k - class)
    Y = np.eye(K)[labels]       
    history = []


    for epoch in range(epochs):

        # X --> N by d Theta - K by d Theta T - d by K
        
        # Z = N by K (데이타별로 클래스 분포 )
        Z = X @ theta.T + b
        P = softmax(Z)

        loss = -np.sum(Y * np.log(P + 1e-12)) / N
        history.append(loss)

        # P - Y N X K
        # X - N by D
        #dtheta K x D -- 클래스별로 초기화해야할 theta 행렬

        dtheta = (P-Y).T @ X / N
        db = (P - Y).mean(axis=0)  # (K,)

        theta = theta - lr * dtheta
        b = b - lr*db

        return theta, b, history
    
def evaluate(X_test,labels_test,W,b):

    #X를 완성된 선형 모델과 시그모이드 함수에 집어 넣고 loss와 정답률 게산해서 출력


    m = X_test.shape[0]

    #행렬곱은 왼쪽은 행이 뭔지 오른쪽은 열이 뭔지를 보면 차원 맞추기가 싶다
    #웬만하면 행이 데이터의 인덱스가 되도록 맞추자
    #P도 행이 데이터 인덱스, 열이 클래스별 확률
    #P = N by K
    
    Z =  X_test @ W.T + b
    P = softmax(Z)

    #정답칸의 확률만 꺼내서 y와 곱 --> loss
    #정답이 아닌 건 0과 곱하기 때문
    loss = -np.mean(np.log(P[np.arange(m), labels_test] + 1e-12))
    
    pred = P.argmax(axis=1)                        # (m,)
    acc = (pred == labels_test).mean()             # True/False의 평균 = 정답 비율

    return loss, acc