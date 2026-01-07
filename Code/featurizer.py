def get_features(pair1, pair2):
    import numpy as np
    from scipy.spatial import distance
    import warnings

    warnings.filterwarnings("ignore", category=RuntimeWarning)

    featmat = []

    for i in range(pair1.shape[0]):
        v1 = pair1[i, :]
        v2 = pair2[i, :]

        if hasattr(v1, "toarray"):  # sparse
            v1 = v1.toarray().ravel()
            v2 = v2.toarray().ravel()
        else:  # numpy.matrix
            v1 = np.asarray(v1).ravel()
            v2 = np.asarray(v2).ravel()

        tempfeat = [
            distance.euclidean(v1, v2),
            distance.sqeuclidean(v1, v2),
            distance.minkowski(v1, v2, p=1),
            distance.cosine(v1, v2),
            distance.correlation(v1, v2),
            distance.chebyshev(v1, v2)
        ]

        featmat.append(tempfeat)

    featmat = np.array(featmat)
    featmat = np.nan_to_num(featmat)  # critical safety line
    return featmat
