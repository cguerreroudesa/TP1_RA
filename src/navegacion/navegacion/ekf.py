import numpy as np


class EKF:
    def __init__(self, V, W, x0=None, P0=None):
        """
        V:  covarianza del ruido de odometría (2x2)
            diagonal de cuántos metros y radianes de error por paso

        W:  covarianza del ruido de medición (2x2)
            diagonal del error del GPS/cámara en metros
        """
        self.state = x0.copy() if x0 is not None else np.zeros(3) 
        self.PredictionCovariance = P0.copy() if P0 is not None else np.eye(3) * 0.01

        self.OdometryNoiseCov = V  
        self.SensorNoiseCov = W  

        self.H = np.array([
            [1, 0, 0],
            [0, 1, 0]
        ], dtype=float)

        self.history = []

    def predict(self, v, omega, dt):
        """
        Paso de predicción. Cuando llega un dato de odometría.

        v:     velocidad lineal
        omega: velocidad angular
        dt:    tiempo desde el último paso
        """

        delta_d = v * dt 
        delta_theta = omega * dt 

        theta = self.state[2]

        # El robot gira y luego avanza en esa dirección.
        self.state = self.state + np.array([
            delta_d * np.cos(theta + delta_theta),
            delta_d * np.sin(theta + delta_theta),
            delta_theta
        ])

        # derivada de la función de movimiento respecto al estado (error es mayor si el robot está girando y avanza mucho)
        Fx = np.array([
            [1, 0, -delta_d * np.sin(theta + delta_theta)],
            [0, 1,  delta_d * np.cos(theta + delta_theta)],
            [0, 0,  1]
        ])

        # Jacobiano respecto al ruido de odometría V
        Fv = np.array([ 
            [np.cos(theta + delta_theta), -delta_d * np.sin(theta + delta_theta)],
            [np.sin(theta + delta_theta),  delta_d * np.cos(theta + delta_theta)],
            [0,                            1]
        ])

        # Agarra la incertidumbre que ya tenías y la proyecta hacia adelante usando la pendiente del movimiento (Fx).
        covariance_predicted = Fx @ self.PredictionCovariance @ Fx.T
        predicted_odometry_noise = Fv @ self.OdometryNoiseCov @ Fv.T

        self.PredictionCovariance = covariance_predicted + predicted_odometry_noise

        self._save()

    def update(self, z):
        """
        Paso de corrección 
        z: np.array([px_medido, py_medido])
        """

        y = z - self.H @ self.state # Innovación, lo que medi menos lo que esperaba (posic GPS - posic predicha)
        S = self.H @ self.PredictionCovariance @ self.H.T + self.SensorNoiseCov


        # El ruido del sensor nos dice si es preciso o no. Si es preciso confiamos en él entonces K es grande y corrije mucho.
        K = self.PredictionCovariance @ self.H.T @ np.linalg.inv(S)

        self.state = self.state + K @ y
        self.PredictionCovariance = (np.eye(3) - K @ self.H) @ self.PredictionCovariance

        if self.history:
            self.history[-1] = {'x': self.state.copy(), 'P': self.PredictionCovariance.copy()}

    def _save(self):
        self.history.append({
            'x': self.state.copy(),
            'P': self.PredictionCovariance.copy()
        })