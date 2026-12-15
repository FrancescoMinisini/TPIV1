import numpy as np

class Correlations:

    def __init__(self, samples, n_up, n_down, ratio=None, seed=123):

        self.n_up = n_up
        self.n_down = n_down
        self.ratio = ratio

        self.X = np.asarray(samples).reshape(
            samples.shape[0],
            samples.shape[1],
            n_up + n_down, 2
        )

        self.rng = np.random.default_rng(seed)

        # Pair independent Markov chains
        ids = self.rng.permutation(len(self.X))
        self.pairs = ids[:2*(len(ids)//2)].reshape(-1, 2)

    def position(self, edges, epsilon=0.25):

        edges = np.asarray(edges)

        def hist(up, down):

            # Relative coordinates
            s = up[:, :, None, :] - down[:, None, :, :]

            # Center-of-mass coordinates
            R = (up[:, :, None, :] + down[:, None, :, :])/2

            # Select nearby particles
            mask = np.linalg.norm(s, axis=-1) < epsilon

            return np.histogram(
                np.linalg.norm(R, axis=-1)[mask],
                bins=edges
            )[0]

        blocks = []

        for a, b in self.pairs:

            ua = self.X[a, :, :self.n_up]
            da = self.X[a, :, self.n_up:]

            ub = self.X[b, :, :self.n_up]
            db = self.X[b, :, self.n_up:]

            # Correlated pairs: same configuration
            raw = hist(ua, da) + hist(ub, db)

            # Uncorrelated pairs: different chains
            ref = hist(ua, db) + hist(ub, da)

            # Annulus area x relative-coordinate area
            area = np.pi * np.diff(edges**2) * np.pi * epsilon**2

            blocks.append(
                (raw - ref) / (2 * len(ua) * area)
            )

        r = (edges[1:] + edges[:-1])/2

        return r, *self.stats(blocks)


    def momentum(self, p, n_shifts=16, cutoff=4.0, n_angles=8):

        p = np.asarray(p)

        # Momentum vectors at different angles
        theta = 2*np.pi*np.arange(n_angles)/n_angles
        directions = np.stack(
            (np.cos(theta), np.sin(theta)), axis=1
        )

        k = (p[:, None, None]*directions[None, :, :]).reshape(-1, 2)

        # Importance-sampling and Fourier normalization
        factor = np.pi * cutoff**2 / (2*np.pi)**2

        def shifts(T):

            rho = cutoff * np.sqrt(self.rng.random(T))
            angle = 2*np.pi * self.rng.random(T)

            return rho[:, None] * np.stack(
                (np.cos(angle), np.sin(angle)), axis=1
            )

        def estimate(X):

            T = len(X)

            U = np.zeros(len(k))
            D = np.zeros(len(k))
            G = np.zeros(len(k))

            old = X.reshape(T, -1)

            for _ in range(n_shifts):

                s, t = shifts(T), shifts(T)

                # Displace one spin-up particle
                Xu = X.copy()
                Xu[:, 0] += s

                # Displace one spin-down particle
                Xd = X.copy()
                Xd[:, self.n_up] += t

                # Displace both particles simultaneously
                Xud = Xu.copy()
                Xud[:, self.n_up] += t

                # Wavefunction ratios
                ru = np.asarray(self.ratio(Xu.reshape(T, -1), old))
                rd = np.asarray(self.ratio(Xd.reshape(T, -1), old))
                rud = np.asarray(self.ratio(Xud.reshape(T, -1), old))

                # One-body and two-body contributions
                U += np.mean(ru[:, None] * np.cos(s @ k.T), axis=0)

                D += np.mean(rd[:, None] * np.cos(t @ k.T), axis=0)

                G += np.mean(
                    rud[:, None] * np.cos((s-t) @ k.T),
                    axis=0
                )

            # Include particle multiplicities
            U *= self.n_up * factor / n_shifts

            D *= self.n_down * factor / n_shifts

            G *= self.n_up * self.n_down * factor**2 / n_shifts

            return U, D, G

        blocks = []

        for a, b in self.pairs:

            ua, da, ga = estimate(self.X[a])
            ub, db, gb = estimate(self.X[b])

            # Subtract independent one-body contributions
            C = (ga + gb - ua*db - ub*da)/2

            # Angular average
            C = C.reshape(len(p), n_angles).mean(axis=1)

            blocks.append(C)

        return p, *self.stats(blocks)


    @staticmethod
    def stats(blocks):

        blocks = np.asarray(blocks)

        mean = blocks.mean(axis=0)

        error = (
            blocks.std(axis=0, ddof=1)/np.sqrt(len(blocks))
            if len(blocks) > 1
            else np.full_like(mean, np.nan)
        )

        return mean, error