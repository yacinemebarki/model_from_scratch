import numpy as np

from ..base import model


def k_means(x,k,max_iters=10):
    n_samples, n_features = x.shape
    idx=np.random.choice(n_samples,k,replace=False)
    centroids=x[idx]
    for i in range(max_iters):
        labels=np.zeros(n_samples)
        for j in range(n_samples):
            
            distances=np.linalg.norm(x[j]-centroids[0])
            cluster=0
            for c in range(1,k):
                dist=np.linalg.norm(x[j]-centroids[c])
                if dist<distances:
                    distances=dist
                    cluster=c
            labels[j]=cluster
        for c in range(k):
            points=x[labels==c]
            if len(points)>0:
                centroids[c]=np.mean(points,axis=0)
    return labels,centroids                


class k_means_model(model):
    def __init__(self, labels=None, centroids=None):
        self.labels = labels
        self.centroids = centroids

    def fit(self, x, k, max_iters=10):
        self.labels, self.centroids = k_means(x, k, max_iters)
        return self.labels, self.centroids

    def predict(self, x):
        n_samples = x.shape[0]
        labels = np.zeros(n_samples)
        for j in range(n_samples):
            distances = np.linalg.norm(x[j] - self.centroids[0])
            cluster = 0
            for c in range(1, len(self.centroids)):
                dist = np.linalg.norm(x[j] - self.centroids[c])
                if dist < distances:
                    distances = dist
                    cluster = c
            labels[j] = cluster
        return labels
