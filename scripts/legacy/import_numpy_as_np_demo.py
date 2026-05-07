import numpy as np
import matplotlib.pyplot as plt

import logo

#plt.style.use('hope_thin.mplstyle')


x = np.linspace(0, 10, num = 100)

m = 1
c = 2

y = m * x + c

fig, ax = plt.subplots(1,1)
ax.plot(x, y)

logo.add_logo(ax)

fig.tight_layout()

plt.show()






