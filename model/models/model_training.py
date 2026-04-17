from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

def train_with_cv(model, X, y, cv_splits=10, cv_repeats=10, scoring='f1'):
    cv = RepeatedStratifiedKFold(n_splits=cv_splits, n_repeats=cv_repeats, random_state=42)
    scores = cross_val_score(model, X, y, scoring=scoring, cv=cv, n_jobs=-1)
    return scores.mean(), scores.std()
