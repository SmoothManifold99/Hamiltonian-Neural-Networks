def fit_field(model, X_train, y_train, X_val, y_val, epochs=100):
    return model.fit(X_train, y_train, epochs=epochs, batch_size=64,
                     validation_data=(X_val, y_val), verbose=0)
