/* content-en/92-appendix-c-resources.js - Appendix C: Resource Map and Reading Paths */

COURSE.registerEn({

  id: "appC",

  title: "Appendix C · Resources",

  tags: ["Appendix", "Resources", "Reading paths"],

  body: String.raw`
<p class="lead">
  To learn large models and modern deep learning well, knowing how to call a few ready-made APIs is not enough. You also need to work out how these four areas connect: <strong>mathematical foundations, architecture breakdowns, training dynamics, and infrastructure</strong>.
  This appendix collects <strong>160 academic and open-source engineering sources</strong> (DeepMind, OpenAI, Anthropic, Meta FAIR, Stanford CS224N/CS336, CMU, and others),
  split into four categories covering mathematical principles, system architectures, and practical training, with a reading order laid out.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Set reading levels before you read papers</h4>
  <p>
    However many sources you have, first set yourself a reading hierarchy:<br />
    1. <strong>Axioms and theorems (mathematical foundations)</strong>: Do not just memorize conclusions. Work through the proofs yourself, then look at what they correspond to in physical systems (conservation of audio energy and phase-space stability both count).<br />
    2. <strong>Operators and equivalence (architecture breakdowns)</strong>: Look at how the associative law of matrix multiplication can be rearranged (the duality between linear attention and state spaces is one example). Also keep track of the asymptotic orders of parameter count, time complexity, and VRAM complexity separately.<br />
    3. <strong>Optimization and phase transitions (training dynamics)</strong>: Watch three things: power-law scaling of loss, the spectral radius of Hessian curvature, and the numerical range of gradients in low-bit floating point.<br />
    4. <strong>Physics and walls (infrastructure)</strong>: Keep the two ceilings of memory bandwidth and communication latency in mind. Even the best algorithm design has to be Hardware-aware.
  </p>
</section>

<h3>1. A panoramic map of 160 sources</h3>

<h4>1.1 Pillar one - Mathematical foundations (40 works on linear algebra, spectral theory, optimization, measure, and dynamical systems)</h4>
<p>
  Mathematics is the X-ray that lets you see through technical packaging. Attention, low-rank decomposition, positional rotation, and flow matching are, at heart, implementations of functional analysis, differential geometry, and high-dimensional statistics in finite-precision floating point.
</p>
<table class="tbl small">
  <thead><tr><th>No.</th><th>Paper / Course / Report</th><th>Institution / Author</th><th>Key mathematical and engineering conclusions</th><th>Key mathematics and reading insights</th></tr></thead>
  <tbody>
    <tr>
      <td><code>#001</code></td>
      <td><strong><a href="https://math.mit.edu/~gs/learningfromdata/" target="_blank" rel="noopener">Linear Algebra and Learning from Data</a></strong></td>
      <td>Gilbert Strang (MIT)</td>
      <td>A deep network's forward pass alternates affine maps and nonlinear activations. The book proves that singular value decomposition (SVD) gives the optimal low-rank truncation under unitarily invariant norms, and explains how the spectral norm of a weight matrix determines whether gradient flow stays stable.</td>
      <td>A starting foundation for linear algebra and principal component analysis. Use it to understand low-rank decomposition of weight matrices and the relationship between eigenvalue-spectrum decay and parameter redundancy.</td>
    </tr>
    <tr>
      <td><code>#002</code></td>
      <td><strong><a href="https://epubs.siam.org/doi/book/10.1137/1.9780898719574" target="_blank" rel="noopener">Numerical Linear Algebra</a></strong></td>
      <td>Lloyd N. Trefethen & David Bau III (Oxford)</td>
      <td>Classic criteria for numerical stability: the condition number kappa(A) and backward error analysis. It explains how QR decomposition and Householder transformations keep rounding errors in floating-point matrix multiply-accumulate operations under control.</td>
      <td>A core reference for numerical analysis. Use it to bound accumulation errors in mixed precision training and understand why orthogonalization can prevent numerical underflow.</td>
    </tr>
    <tr>
      <td><code>#003</code></td>
      <td><strong><a href="https://terrytao.wordpress.com/books-and-preprints/topics-in-random-matrix-theory/" target="_blank" rel="noopener">Topics in Random Matrix Theory</a></strong></td>
      <td>Terence Tao (UCLA)</td>
      <td>Rigorously proves the Wigner Semicircular Law and the Marchenko-Pastur Law, providing the mathematical foundations for convergence properties of the spectral radius of high-dimensional random matrices.</td>
      <td>Use it to understand the singular-value distributions behind weight initialization methods such as Xavier / He. Also watch for extreme singular values causing local activations to collapse when sequences get very long.</td>
    </tr>
    <tr>
      <td><code>#004</code></td>
      <td><strong><a href="https://doi.org/10.1017/CBO9781139020411" target="_blank" rel="noopener">Matrix Analysis (2nd Edition)</a></strong></td>
      <td>Roger A. Horn & Charles R. Johnson (Johns Hopkins)</td>
      <td>The standard reference for the Perron-Frobenius theorem, the Schur Complement, and the Loewner Order on positive-definite matrices.</td>
      <td>A source for Markov chains and the spectral theory of nonnegative matrices. Use it to analyze the eigenvalue distribution of Softmax probability matrices and autoregressive convergence.</td>
    </tr>
    <tr>
      <td><code>#005</code></td>
      <td><strong><a href="https://link.springer.com/article/10.1007/BF02288367" target="_blank" rel="noopener">The Approximation of One Matrix by Another of Lower Rank</a></strong></td>
      <td>Carl Eckart & Gale Young (Psychometrika)</td>
      <td>The Eckart-Young-Mirsky Theorem: the optimal rank-k approximation to any matrix A under the Frobenius norm and spectral norm is given by truncated SVD.</td>
      <td>A core result in low-rank approximation and matrix manifolds. It rigorously proves that a weight-update matrix with low intrinsic dimension can be compressed without loss into a very low-rank subspace. This is the theoretical premise behind low-rank fine-tuning.</td>
    </tr>
    <tr>
      <td><code>#006</code></td>
      <td><strong><a href="https://web.stanford.edu/~boyd/cvxbook/" target="_blank" rel="noopener">Convex Optimization</a></strong></td>
      <td>Stephen Boyd & Lieven Vandenberghe (Stanford)</td>
      <td>A modern classic on convex sets, convex functions, duality theory, and KKT conditions. It proves global convergence of subgradient and Lagrange multiplier methods in constrained optimization.</td>
      <td>Come back to this book when solving for an optimum with equality or inequality constraints.</td>
    </tr>
    <tr>
      <td><code>#007</code></td>
      <td><strong><a href="https://link.springer.com/book/10.1007/978-1-4419-8853-9" target="_blank" rel="noopener">Introductory Lectures on Convex Optimization</a></strong></td>
      <td>Yurii Nesterov (UC Louvain)</td>
      <td>Proves a convergence lower bound of O(1/k^2) for first-order black-box smooth convex optimization algorithms and introduces Nesterov accelerated gradient (NAG), giving the theoretical ceiling for momentum-based optimizers.</td>
      <td>Use it to understand the acceleration mechanism of the momentum coefficient beta_1 in AdamW. When smoothly optimizing audio transition curves, Nesterov momentum damping can suppress unwanted high-frequency ringing.</td>
    </tr>
    <tr>
      <td><code>#008</code></td>
      <td><strong><a href="https://www.sciencedirect.com/science/article/abs/pii/0041555364901375" target="_blank" rel="noopener">Some Methods of Speeding Up the Convergence of Iteration Methods</a></strong></td>
      <td>Boris T. Polyak (USSR Academy of Sciences)</td>
      <td>Introduces the Heavy-Ball Method: it compares momentum to a physical damped oscillator in a second-order ordinary differential equation, and proves that momentum can speed up convergence of the spectral gap on strongly convex quadratic functions.</td>
      <td>View optimization algorithms as damped dynamical systems in physics, then work through kinetic-energy conservation and Lyapunov stability yourself.</td>
    </tr>
    <tr>
      <td><code>#009</code></td>
      <td><strong><a href="https://www.cambridge.org/core/books/optimization-for-data-analysis/9781108488884" target="_blank" rel="noopener">Optimization for Data Analysis</a></strong></td>
      <td>Stephen J. Wright & Benjamin Recht (Wisconsin / Berkeley)</td>
      <td>Covers nonconvex stochastic optimization, manifold optimization, and coordinate descent in modern data science, and systematically discusses how stochastic-gradient variance scales with Batch Size.</td>
      <td>Read it to understand the Gradient Noise Scale in large-batch training. It is useful when adjusting learning rate schedules for fine-tuning and post-training.</td>
    </tr>
    <tr>
      <td><code>#010</code></td>
      <td><strong><a href="https://epubs.siam.org/doi/10.1137/16M1080173" target="_blank" rel="noopener">Optimization Methods for Large-Scale Machine Learning</a></strong></td>
      <td>Léon Bottou, Frank E. Curtis, Jorge Nocedal (SIAM Review)</td>
      <td>A systematic set of convergence theorems for large-scale stochastic gradient methods in deep learning (SGD, momentum methods, adaptive learning rate algorithms), clarifying the tradeoff between sample noise and second-order curvature estimates.</td>
      <td>Use it for a theoretical diagnosis when loss starts oscillating in a model-ladder experiment, and to decide when to switch back from AdamW to SGD.</td>
    </tr>
    <tr>
      <td><code>#011</code></td>
      <td><strong><a href="https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X" target="_blank" rel="noopener">Elements of Information Theory (2nd Edition)</a></strong></td>
      <td>Thomas M. Cover & Joy A. Thomas (Stanford)</td>
      <td>A rigorous axiomatic framework for Shannon entropy, mutual information, Kullback-Leibler divergence, differential entropy, and the Data Processing Inequality.</td>
      <td>A foundational information-theory reference. To understand why cross-entropy is defined this way, read its proof of measure uniqueness.</td>
    </tr>
    <tr>
      <td><code>#012</code></td>
      <td><strong><a href="https://www.inference.org.uk/itprnn/book.html" target="_blank" rel="noopener">Information Theory, Inference, and Learning Algorithms</a></strong></td>
      <td>David J.C. MacKay (Cambridge, Cavendish Laboratory)</td>
      <td>A classic Cambridge textbook: it brings Bayesian inference, channel coding, and neural networks together in the Gibbs-distribution framework of statistical physics, explaining variational free energy and maximum a posteriori estimation in depth.</td>
      <td>Required reading for Charles's application to mathematics at Cambridge (the Cavendish / DAMTP tradition). Use it to understand a model's posterior uncertainty and to express audio loudness smoothing (LUFS) as a Bayesian prior constraint.</td>
    </tr>
    <tr>
      <td><code>#013</code></td>
      <td><strong><a href="https://link.springer.com/book/10.1007/978-3-540-71050-9" target="_blank" rel="noopener">Optimal Transport: Old and New</a></strong></td>
      <td>Cédric Villani (Fields Medalist, ENS Lyon)</td>
      <td>An authoritative monograph on the measure geometry of the Monge-Kantorovich optimal transport problem, rigorously defining Wasserstein distance and Displacement Interpolation.</td>
      <td>A classic work on optimal transport. It uses geodesic distance instead of Euclidean distance to measure the displacement between two probability distributions.</td>
    </tr>
    <tr>
      <td><code>#014</code></td>
      <td><strong><a href="https://proceedings.neurips.cc/paper/2013/file/af21d60519c4203fcf52e204647e3240-Paper.pdf" target="_blank" rel="noopener">Sinkhorn Distances: Lightspeed Computation of Optimal Transport</a></strong></td>
      <td>Marco Cuturi (NeurIPS / Google DeepMind)</td>
      <td>Introduces Entropy Regularization and uses the matrix-scaling Sinkhorn-Knopp algorithm to reduce optimal transport computation to matrix-vector multiplication. It is also fully differentiable and can run in parallel on a GPU.</td>
      <td>Soft alignment in long-sequence attention uses it to obtain a differentiable measure mapping. It is also the fastest way to align the main beats (BPM / Beat Grid) of two songs in audio feature space.</td>
    </tr>
    <tr>
      <td><code>#015</code></td>
      <td><strong><a href="https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-22/issue-1/On-Information-and-Sufficiency/10.1214/aoms/1177729694.full" target="_blank" rel="noopener">On Information and Sufficiency</a></strong></td>
      <td>Solomon Kullback & Richard A. Leibler (Annals of Math Statistics)</td>
      <td>Defines the information divergence D_KL(P||Q) between two probability measures, proves nonnegativity (Gibbs' inequality), and establishes its necessary-and-sufficient relationship with sufficient statistics.</td>
      <td>The original source of the prior reverse-penalty term in Soft Distillation and preference optimization (DPO) losses. The distinction between mode coverage and mode collapse also starts here.</td>
    </tr>
    <tr>
      <td><code>#016</code></td>
      <td><strong><a href="https://rss.onlinelibrary.wiley.com/doi/abs/10.1111/j.2517-6161.1966.tb00626.x" target="_blank" rel="noopener">A General Class of Coefficients of Divergence of One Distribution from Another</a></strong></td>
      <td>S. M. Ali & S. D. Silvey (JRSS)</td>
      <td>Unifies the f-Divergence family (KL divergence, reverse KL, JS divergence, total variation norm TV, Hellinger distance), giving a characterization through conjugate convex functions and properties of convex relaxation.</td>
      <td>Read this when comparing the loss shapes of DPO and KTO: it gives a saturation upper bound on gradients at extreme preference ratios.</td>
    </tr>
    <tr>
      <td><code>#017</code></td>
      <td><strong><a href="https://arxiv.org/abs/1806.07366" target="_blank" rel="noopener">Neural Ordinary Differential Equations</a></strong></td>
      <td>Ricky T. Q. Chen et al. (Toronto, NeurIPS Best Paper)</td>
      <td>Expresses an infinitely deep residual network as an ordinary differential equation initial-value problem (ODE IVP), dh(t)/dt = f(h(t), t, theta), and uses the continuous adjoint sensitivity method (Adjoint Method) for backpropagation with O(1) VRAM.</td>
      <td>A continuous-time view of deep networks: use the Adjoint State Method to differentiate backward in constant memory.</td>
    </tr>
    <tr>
      <td><code>#018</code></td>
      <td><strong><a href="https://www.routledge.com/Nonlinear-Dynamics-and-Chaos-With-Applications-to-Physics-Biology-Chemistry/Strogatz/p/book/9780813349107" target="_blank" rel="noopener">Nonlinear Dynamics and Chaos</a></strong></td>
      <td>Steven H. Strogatz (Cornell)</td>
      <td>A classic textbook on phase-space analysis of first- and second-order nonlinear systems, bifurcation theory (Saddle-node, Hopf), limit cycles, and stability criteria based on Lyapunov exponents.</td>
      <td>Recommended reading for Cambridge Natural Sciences / Mathematics honours degrees. Use it to study the phase-space geometry of Transformer hidden-state trajectories and to ensure fade-in and fade-out curves avoid abrupt bifurcations.</td>
    </tr>
    <tr>
      <td><code>#019</code></td>
      <td><strong><a href="https://arxiv.org/abs/2210.02747" target="_blank" rel="noopener">Flow Matching for Generative Modeling</a></strong></td>
      <td>Yaron Lipman et al. (Meta FAIR / Weizmann)</td>
      <td>Instead of the noise-adding SDE used in diffusion models, it directly regresses the target velocity field along a conditional probability path from optimal transport (Optimal Transport Displacement Interpolation). Training is deterministic and paths are nearly straight.</td>
      <td>Frontier theory for generative models. It builds a direct conditional velocity field between a prior distribution and the target data distribution, bypassing the winding path of Brownian diffusion.</td>
    </tr>
    <tr>
      <td><code>#020</code></td>
      <td><strong><a href="https://arxiv.org/abs/2011.13456" target="_blank" rel="noopener">Score-Based Generative Modeling through Stochastic Differential Equations</a></strong></td>
      <td>Yang Song et al. (Stanford / Google Brain, ICLR Outstanding Paper)</td>
      <td>Unifies score matching (SGM) and denoising diffusion probabilistic models (DDPM), proves equivalence between the forward Ito stochastic differential equation (SDE) and the reverse-time SDE, and gives the corresponding Probability Flow ODE.</td>
      <td>Connects continuous probability flow with integrability. In audio denoising, cross-spectrum transitions, and harmonic recovery, use the reverse probability flow ODE for jitter-free, high-fidelity reconstruction in time.</td>
    </tr>
    <tr>
      <td><code>#021</code></td>
      <td><strong><a href="https://arxiv.org/abs/2104.13478" target="_blank" rel="noopener">Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges</a></strong></td>
      <td>Michael M. Bronstein et al. (Oxford / DeepMind)</td>
      <td>Brings CNNs, RNNs, GNNs, and Transformers together under Klein's Erlangen Programme: symmetry groups, group Equivariance, and Invariance are the sources of their inductive biases.</td>
      <td>If you have a foundation in group theory, differential manifolds, and representation theory, this is the smoothest entry point. Audio signals already have clear symmetry requirements under time shifts (SO(1)) and musical-scale shifts.</td>
    </tr>
    <tr>
      <td><code>#022</code></td>
      <td><strong><a href="https://arxiv.org/abs/1602.07576" target="_blank" rel="noopener">Group Equivariant Convolutional Networks</a></strong></td>
      <td>Taco S. Cohen & Max Welling (Amsterdam, ICML)</td>
      <td>Extends standard convolution from the Euclidean translation group (R^2, +) to the discrete rotation-reflection groups p4 / p4m, guaranteeing equivariant transfer of feature maps under group transformations through its algebraic structure.</td>
      <td>An example of group theory and symmetry in deep learning. Analyze how features form equivariant representations under translation, rotation, and scaling.</td>
    </tr>
    <tr>
      <td><code>#023</code></td>
      <td><strong><a href="https://arxiv.org/abs/1101.2286" target="_blank" rel="noopener">Group Invariant Scattering</a></strong></td>
      <td>Stéphane Mallat (Collège de France, Comm. Pure Appl. Math)</td>
      <td>Introduces the Scattering Transform: it uses wavelet-transform moduli and local integration operators to build group-invariant representations, and rigorously proves Lipschitz Stability under compactly supported diffeomorphic perturbations.</td>
      <td>Small amounts of Time-stretching in music signals make the phase of the short-time Fourier transform (STFT) oscillate wildly. The scattering transform addresses exactly this: it makes criteria for audio transitions more stable.</td>
    </tr>
    <tr>
      <td><code>#024</code></td>
      <td><strong><a href="https://link.springer.com/article/10.1007/BF02551274" target="_blank" rel="noopener">Approximation by Superpositions of a Sigmoidal Function</a></strong></td>
      <td>George Cybenko (Dartmouth, MCSS)</td>
      <td>The original proof of the Universal Approximation Theorem: it uses the Hahn-Banach Theorem and the Riesz representation theorem to prove that a single-hidden-layer network can uniformly approximate continuous functions on compact sets.</td>
      <td>A landmark example of functional analysis applied to neural networks. If you pursue pure mathematical analysis, you should be able to derive this proof yourself. It also explains why polynomial or spline bases can fit fade-in and fade-out curves with high fidelity.</td>
    </tr>
    <tr>
      <td><code>#025</code></td>
      <td><strong><a href="https://ieeexplore.ieee.org/document/256500" target="_blank" rel="noopener">Universal Approximation Bounds for Superpositions of a Sigmoidal Function</a></strong></td>
      <td>Andrew R. Barron (Yale, IEEE Trans IT)</td>
      <td>Breaks through the curse of dimensionality: for a class of functions whose frequency domain has a finite first absolute moment, it proves that a two-layer neural network's mean-square approximation error converges at O(1/n), independent of the input-space dimension d.</td>
      <td>Takes the universal approximation theorem a step toward measure theory: it gives uniform convergence on compact sets and Sobolev-norm error bounds for two-layer feed-forward networks.</td>
    </tr>
    <tr>
      <td><code>#026</code></td>
      <td><strong><a href="https://link.springer.com/chapter/10.1007/978-3-319-21852-6_1" target="_blank" rel="noopener">On the Uniform Convergence of Relative Frequencies of Events to Their Probabilities</a></strong></td>
      <td>V. N. Vapnik & A. Ya. Chervonenkis (Theory of Probability)</td>
      <td>Defines VC dimension and the growth function, and gives finite-sample generalization bounds for uniform convergence of empirical risk minimization (ERM) on independent, identically distributed samples.</td>
      <td>The starting point of statistical learning theory. It explains why VC bounds fail when parameters far outnumber samples; later generalization analyses based on spectral norms build on this point.</td>
    </tr>
    <tr>
      <td><code>#027</code></td>
      <td><strong><a href="https://www.jmlr.org/papers/v3/bartlett02a.html" target="_blank" rel="noopener">Rademacher and Gaussian Complexities: Risk Bounds and Structural Results</a></strong></td>
      <td>Peter L. Bartlett & Shahar Mendelson (JMLR)</td>
      <td>Proposes using empirical Rademacher Complexity to upper-bound generalization error: this complexity measure depends on the data and is much looser than combinatorial VC-dimension bounds.</td>
      <td>Use it to quantify the overfitting risk of linear models and kernel methods on small training sets. It can add a theoretical generalization bound to a permutation test.</td>
    </tr>
    <tr>
      <td><code>#028</code></td>
      <td><strong><a href="https://doi.org/10.1017/9781108627771" target="_blank" rel="noopener">High-Dimensional Statistics: A Non-Asymptotic Viewpoint</a></strong></td>
      <td>Martin J. Wainwright (UC Berkeley / MIT)</td>
      <td>A standard textbook on high-dimensional statistics: Sub-Gaussian random variables, Concentration Inequalities, non-asymptotic matrix concentration bounds, and sparse linear model recovery.</td>
      <td>A core reference for high-dimensional statistics and compressed sensing. It derives the critical phase-transition point of regularization terms in sparse parameter recovery.</td>
    </tr>
    <tr>
      <td><code>#029</code></td>
      <td><strong><a href="https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html" target="_blank" rel="noopener">High-Dimensional Probability: An Introduction with Applications in Data Science</a></strong></td>
      <td>Roman Vershynin (UC Irvine)</td>
      <td>A geometric view of modern probability: concentration of measure on sphere surfaces, the Johnson-Lindenstrauss lemma (JL Lemma), high-dimensional random projections, and error bounds for empirical covariance-matrix estimation.</td>
      <td>Why are high-dimensional embedding vectors almost orthogonal to each other? This book answers through concentration of measure. The scaling factor 1/sqrt(d_k) in Q/K dot products follows the same reasoning.</td>
    </tr>
    <tr>
      <td><code>#030</code></td>
      <td><strong><a href="https://projecteuclid.org/ebooks/institute-of-mathematical-statistics-lecture-notes-monograph-series/Group-representations-in-probability-and-statistics/toc/10.1214/lnms/1215467407" target="_blank" rel="noopener">Group Representations in Probability and Statistics</a></strong></td>
      <td>Persi Diaconis (Stanford)</td>
      <td>Uses Fourier analysis on the symmetric group S_n to solve mixing-time problems for shuffling and random-walk Markov chains, building a bridge between algebraic representation theory and statistical stochastic processes.</td>
      <td>See how group representation theory from pure mathematics solves applied probability problems. Operations in audio mixing such as track rearrangement and energy redistribution also have group-symmetry structures.</td>
    </tr>
    <tr>
      <td><code>#031</code></td>
      <td><strong><a href="https://www.mheducation.com/highered/product/real-complex-analysis-rudin/M9780070542341.html" target="_blank" rel="noopener">Real and Complex Analysis (3rd Edition)</a></strong></td>
      <td>Walter Rudin (Wisconsin-Madison)</td>
      <td>A standard foundational monograph on measure theory, completeness of L^p spaces, the Plancherel Theorem for Fourier transforms, and Cauchy's integral formula.</td>
      <td>A standard reference for Fourier analysis and Hilbert spaces. The book gives a complete proof of why the Plancherel theorem preserves distances.</td>
    </tr>
    <tr>
      <td><code>#032</code></td>
      <td><strong><a href="https://www.wiley.com/en-us/Introductory+Functional+Analysis+with+Applications-p-9780471504597" target="_blank" rel="noopener">Introductory Functional Analysis with Applications</a></strong></td>
      <td>Erwin Kreyszig (Carleton)</td>
      <td>Hilbert Space, spectral theory of bounded linear operators, and the Spectral Theorem for compact self-adjoint operators.</td>
      <td>The self-attention matrix A can be viewed as an operator on a finite-dimensional Hilbert space. Audio signals are square-integrable functions on L^2[0,T]. Both use the same inner-product operations.</td>
    </tr>
    <tr>
      <td><code>#033</code></td>
      <td><strong><a href="https://academic.oup.com/book/26938" target="_blank" rel="noopener">Concentration Inequalities: A Nonasymptotic Theory of Independence</a></strong></td>
      <td>Stéphane Boucheron, Gábor Lugosi, Pascal Massart (Oxford)</td>
      <td>Precise bounds on deviations of functions of independent random variables, using Markov's, Chebyshev's, Hoeffding's, and McDiarmid's inequalities and the entropy method.</td>
      <td>When running a Permutation Test for the model ladder, use it to give non-asymptotic confidence intervals for deviations of empirical p values from theoretical expectations.</td>
    </tr>
    <tr>
      <td><code>#034</code></td>
      <td><strong><a href="https://www.cambridge.org/core/books/sparse-image-and-signal-processing/DEB12FE2C4D26FA58359B28D3F9550F3" target="_blank" rel="noopener">Sparse Image and Signal Processing: Wavelets, Curvelets, Morphological Diversity</a></strong></td>
      <td>Jean-Luc Starck, Fionn Murtagh, Jalal Fadili (Cambridge Univ Press)</td>
      <td>Multiscale geometric analysis and sparse overcomplete-basis representations. It proves that wavelet and curvelet bases have exponentially lower reconstruction Gibbs effects than Fourier bases when processing nonstationary signals with abrupt changes.</td>
      <td>When Percussive Transients such as drums occur at a transition point, use a sparse basis to separate out the transition features.</td>
    </tr>
    <tr>
      <td><code>#035</code></td>
      <td><strong><a href="https://ccrma.stanford.edu/~jos/sasp/" target="_blank" rel="noopener">Spectral Audio Signal Processing</a></strong></td>
      <td>Julius O. Smith III (Stanford CCRMA)</td>
      <td>An authoritative work on audio signal processing: the discrete Fourier transform, sidelobe attenuation of window functions (Hann, Blackman-Harris), and analysis of power-complementary conditions for overlap-add (OLA).</td>
      <td>A classic signal-processing textbook. It derives the necessary and sufficient conditions for overlap-add (OLA) power complementarity all the way from orthogonal decomposition to discrete filters.</td>
    </tr>
    <tr>
      <td><code>#036</code></td>
      <td><strong><a href="http://cs-www.cs.yale.edu/homes/spielman/sagt/" target="_blank" rel="noopener">Spectral and Algebraic Graph Theory</a></strong></td>
      <td>Daniel A. Spielman (Yale, Nevanlinna Prize)</td>
      <td>The Graph Laplacian and Cheeger's Inequality: a graph's second eigenvalue (algebraic connectivity) and optimal cut are fully determined by the spectral gap.</td>
      <td>Useful for analyzing attention-graph connectivity. Build a graph of a music library weighted by key and beat, then use spectral clustering to find a track path that flows smoothly from one song to the next.</td>
    </tr>
    <tr>
      <td><code>#037</code></td>
      <td><strong><a href="https://www.di.ens.fr/~fbach/ltfp_book.pdf" target="_blank" rel="noopener">Learning Theory from First Principles</a></strong></td>
      <td>Francis Bach (INRIA / ENS, Jean-Jacques Moreau Prize)</td>
      <td>Starting from the basic assumptions of convex analysis and empirical processes, systematically derives minimax convergence rates for Kernel Ridge Regression and reproducing kernel Hilbert spaces (RKHS).</td>
      <td>The theoretical source for the ridge-regression baseline in module 09 and experiment E7 (the model ladder). It gives the clearest account of the performance limits of linear models and nonlinear kernel regression.</td>
    </tr>
    <tr>
      <td><code>#038</code></td>
      <td><strong><a href="https://www.jmlr.org/papers/v13/gretton12a.html" target="_blank" rel="noopener">A Kernel Two-Sample Test</a></strong></td>
      <td>Arthur Gretton et al. (UCL Gatsby / Max Planck, JMLR)</td>
      <td>Introduces a nonparametric two-sample test based on Maximum Mean Discrepancy (MMD): after embedding feature maps in an RKHS, it directly measures the distance between two distributions using the Hilbert norm.</td>
      <td>MMD is the most direct way to check whether a synthetic audio set and a real mixing set come from the same distribution, without paying the dimensionality penalty of multiple testing.</td>
    </tr>
    <tr>
      <td><code>#039</code></td>
      <td><strong><a href="https://ieeexplore.ieee.org/document/1614066" target="_blank" rel="noopener">Compressed Sensing</a></strong></td>
      <td>David L. Donoho (Stanford, Shaw Prize / Gauss Prize)</td>
      <td>Foundational work in compressed sensing: when a signal is sparse in an orthogonal basis, a random measurement matrix at far below the Nyquist sampling rate can reconstruct the original signal exactly with very high probability through L1-norm minimization.</td>
      <td>Read this first as an introduction: it is where the restricted isometry property (RIP) enters compressed sensing.</td>
    </tr>
    <tr>
      <td><code>#040</code></td>
      <td><strong><a href="https://ieeexplore.ieee.org/document/4016283" target="_blank" rel="noopener">Near-Optimal Signal Recovery From Random Projections: Universal Encoding Strategies?</a></strong></td>
      <td>Emmanuel Candès & Terence Tao (Caltech / UCLA, IEEE Trans IT)</td>
      <td>Proves the Restricted Isometry Property (RIP), giving optimal constant bounds on errors in robust signal recovery through convex programming with incoherent dictionaries.</td>
      <td>A good paper to discuss in depth in a mathematics interview: incoherent dictionaries, convex programming, and random projections connect into one complete chain of proof.</td>
    </tr>
  </tbody>
</table>

<h4>1.2 Pillar two - Architecture breakdowns (40 works on attention, state spaces, MoE, positional encoding, and reasoning architectures)</h4>
<p>
  From the original Transformer's dot-product self-attention to state space models (SSM) such as Mamba, then DeepSeek's latent attention (MLA) and MoE, architecture development has always searched for a Pareto optimum between computational complexity and inductive bias.
</p>
<table class="tbl small">
  <thead><tr><th>No.</th><th>Paper / Course / Report</th><th>Institution / Author</th><th>Key mathematical and engineering conclusions</th><th>Key mathematics and reading insights</th></tr></thead>
  <tbody>
    <tr>
      <td><code>#041</code></td>
      <td><strong><a href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noopener">Attention Is All You Need</a></strong></td>
      <td>Ashish Vaswani et al. (Google Brain / Research)</td>
      <td>Stops relying on recurrent networks and introduces pure Multi-Head Attention and the standard encoder-decoder architecture, establishing a connection pattern of O(T^2 d) similarity addressing followed by position-wise feed-forward operations.</td>
      <td>A cornerstone of modern deep learning. With recurrence and convolution removed, dot-product self-attention became the backbone of sequence modeling.</td>
    </tr>
    <tr>
      <td><code>#042</code></td>
      <td><strong><a href="https://arxiv.org/abs/1409.0473" target="_blank" rel="noopener">Neural Machine Translation by Jointly Learning to Align and Translate</a></strong></td>
      <td>Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio (Montreal)</td>
      <td>Introduces Additive Attention, allowing a model for the first time to dynamically align different input-sequence time steps while generating output, breaking the information bottleneck of a fixed-length context vector.</td>
      <td>A classic alignment method from before dot-product attention. When aligning continuous features of two audio tracks, additive-attention weights are often smoother than dot-product weights and have a single peak.</td>
    </tr>
    <tr>
      <td><code>#043</code></td>
      <td><strong><a href="https://arxiv.org/abs/1508.04025" target="_blank" rel="noopener">Effective Approaches to Attention-based Neural Machine Translation</a></strong></td>
      <td>Minh-Thang Luong, Hieu Pham, Christopher D. Manning (Stanford, EMNLP)</td>
      <td>Systematically compares Dot, General, and Concat attention scoring functions, and introduces a Local Attention window mechanism.</td>
      <td>Local attention windows are the predecessors of today's Sliding Window / streaming audio models. Crossfading between songs also only requires watching a fixed few seconds before and after the transition.</td>
    </tr>
    <tr>
      <td><code>#044</code></td>
      <td><strong><a href="https://arxiv.org/abs/1803.02155" target="_blank" rel="noopener">Self-Attention with Relative Position Representations</a></strong></td>
      <td>Peter Shaw, Jakob Uszkoreit, Ashish Vaswani (Google Brain)</td>
      <td>Replaces absolute-coordinate positional encoding with relative coordinates: it injects relative displacement offsets a_{i-j}^K and a_{i-j}^V into self-attention dot products and value-vector projections respectively, making sequence-length extrapolation more stable.</td>
      <td>The relative-position idea behind RoPE and ALiBi starts here. Audio transitions only care about the relative time difference Delta t from the Split Point, not the absolute playback time in seconds for the whole song.</td>
    </tr>
    <tr>
      <td><code>#045</code></td>
      <td><strong><a href="https://arxiv.org/abs/1901.02860" target="_blank" rel="noopener">Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context</a></strong></td>
      <td>Zihang Dai, Zhilin Yang et al. (CMU / Google Brain)</td>
      <td>Introduces Segment-level Recurrence and relative positional encoding, breaking the fixed-input-length barrier so the model can use historical KV caches across segments without repeated forward computation.</td>
      <td>The core idea for streaming generation of long audio: cache previous audio segments in a recurrent state, so the following segments can join smoothly while the current segment plays.</td>
    </tr>
    <tr>
      <td><code>#046</code></td>
      <td><strong><a href="https://arxiv.org/abs/2006.16236" target="_blank" rel="noopener">Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention</a></strong></td>
      <td>Angelos Katharopoulos et al. (Idiap, ICML)</td>
      <td>Replaces Softmax with a kernel feature map phi(x), using matrix multiplication's associative law (phi(Q) phi(K)^T) V = phi(Q) (phi(K)^T V) to reduce time complexity to O(T d^2). Autoregressive inference then becomes an RNN with constant space.</td>
      <td>A template for linear attention: use the kernel trick to reduce complexity from O(T^2) to O(T). Reordering multiplication through matrix associativity enables streaming.</td>
    </tr>
    <tr>
      <td><code>#047</code></td>
      <td><strong><a href="https://arxiv.org/abs/2312.00752" target="_blank" rel="noopener">Mamba: Linear-Time Sequence Modeling with Selective State Spaces</a></strong></td>
      <td>Albert Gu & Tri Dao (CMU / Princeton)</td>
      <td>Moves beyond the limits of traditional continuous linear time-invariant systems (LTI), introducing a Selective SSM whose parameters change dynamically with the input, paired with a hardware-aware parallel prefix-scan operator tailored to GPU SRAM.</td>
      <td>A non-attention architecture now competing directly with Transformers. Its continuous state space equation h'(t) = A h(t) + B x(t) is exactly isomorphic to the time-domain response equation of analog-circuit audio filters.</td>
    </tr>
    <tr>
      <td><code>#048</code></td>
      <td><strong><a href="https://arxiv.org/abs/2405.21060" target="_blank" rel="noopener">Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality</a></strong></td>
      <td>Tri Dao & Albert Gu (Princeton / CMU, Mamba-2)</td>
      <td>Establishes structured state space duality (SSD): it rigorously proves the mathematical equivalence between semiseparable matrix multiplication and certain causal attention, using Tensor Cores for block-diagonal computation 2-8 times faster than Mamba-1.</td>
      <td>Unifies recurrent updates and attention multiplication as projections of the same positive-semidefinite Gram matrix in different bases.</td>
    </tr>
    <tr>
      <td><code>#049</code></td>
      <td><strong><a href="https://arxiv.org/abs/2305.13048" target="_blank" rel="noopener">RWKV: Reinventing RNNs for the Transformer Era</a></strong></td>
      <td>Bo Peng et al. (RWKV Foundation, EMNLP)</td>
      <td>Combines the parallel trainability of Transformers with the O(1) inference advantage of RNNs, recursively compressing historical states into a fixed-length vector through channel-mixing and time-mixing operators.</td>
      <td>A reference route for small on-device models. Look at how architectures in the 1B to 3B range adapt under tight VRAM constraints and how far their knowledge density can go.</td>
    </tr>
    <tr>
      <td><code>#050</code></td>
      <td><strong><a href="https://arxiv.org/abs/2307.08621" target="_blank" rel="noopener">Retentive Network: A Successor to Transformer for Large Language Models</a></strong></td>
      <td>Yutao Sun et al. (Microsoft Research)</td>
      <td>Introduces the retentive network (RetNet), supporting three parallel representations: parallel training, recurrent inference, and chunkwise recurrent long-text processing. It introduces complex decay exponents as explicit decaying memory.</td>
      <td>The complex exponential decay factor e^{-gamma (i-j)} has the same form as the decay law for acoustic reverberation time (RT60), so it can directly model musical reverberation.</td>
    </tr>
    <tr>
      <td><code>#051</code></td>
      <td><strong><a href="https://arxiv.org/abs/1701.06538" target="_blank" rel="noopener">Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer</a></strong></td>
      <td>Noam Shazeer et al. (Google Brain, ICLR)</td>
      <td>Introduces a sparsely gated mixture of experts (MoE) layer: a differentiable gating network dynamically routes each token to activate only a tiny subset of experts (Top-K), expanding parameter count tens of times while keeping compute constant.</td>
      <td>The basic way to resolve the conflict between model capacity and compute cost. When modeling across music genres, transitions in electronic, classical, and jazz music can go to different expert networks.</td>
    </tr>
    <tr>
      <td><code>#052</code></td>
      <td><strong><a href="https://arxiv.org/abs/2101.03961" target="_blank" rel="noopener">Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity</a></strong></td>
      <td>William Fedus, Barret Zoph, Noam Shazeer (Google Brain, JMLR)</td>
      <td>Radically simplifies routing to Top-1 single-expert assignment, introducing a matching expert Capacity Factor and auxiliary load-balancing loss, and trains the first trillion-parameter sparse model.</td>
      <td>Read this for the All-to-All overhead bottleneck in distributed training. For small on-device audio models, Top-1 routing avoids memory fragmentation from combining multiple experts.</td>
    </tr>
    <tr>
      <td><code>#053</code></td>
      <td><strong><a href="https://arxiv.org/abs/2006.16668" target="_blank" rel="noopener">GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding</a></strong></td>
      <td>Dmitry Lepikhin et al. (Google Research, ICLR)</td>
      <td>Combines compiler SPMD automatic-sharding annotations with Top-2 gating to standardize communication alignment for Expert Parallelism across multi-TPU/GPU clusters.</td>
      <td>Automatic sharded parallelism with Mesh / PartitionSpec in JAX follows this approach. It is the systems foundation for module 06 and experiment E6.</td>
    </tr>
    <tr>
      <td><code>#054</code></td>
      <td><strong><a href="https://arxiv.org/abs/2401.04088" target="_blank" rel="noopener">Mixtral of Experts</a></strong></td>
      <td>Albert Q. Jiang et al. (Mistral AI)</td>
      <td>A representative open-source MoE architecture: each token in the 8x7B architecture dynamically activates 2 experts (using 13B active compute while reaching the knowledge capacity of a 70B dense model), with SwiGLU and GQA throughout.</td>
      <td>A common configuration for practical engineering. Gating does not have to be complicated: if the FFN representations are strong enough, Top-2 linear weighting can generalize well.</td>
    </tr>
    <tr>
      <td><code>#055</code></td>
      <td><strong><a href="https://arxiv.org/abs/2405.04434" target="_blank" rel="noopener">DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model</a></strong></td>
      <td>DeepSeek-AI (DeepSeek Technical Report)</td>
      <td>Introduces multi-head latent attention (MLA): it projects KV vectors into latent vectors at low rank to compress the KV Cache by 93.3%, and pioneers DeepSeekMoE's fine-grained expert segmentation and shared-expert architecture.</td>
      <td>A representative work in co-designing low-rank decomposition and architecture. MLA's low-rank compression can also directly compress historical-state buffers for multiple audio tracks.</td>
    </tr>
    <tr>
      <td><code>#056</code></td>
      <td><strong><a href="https://arxiv.org/abs/2412.19437" target="_blank" rel="noopener">DeepSeek-V3 Technical Report</a></strong></td>
      <td>DeepSeek-AI</td>
      <td>Auxiliary-loss-free Load Balancing: adaptive biases replace penalty losses, removing interference with the main-task gradient. It uses FP8 mixed precision and Multi-Token Prediction (MTP) throughout.</td>
      <td>The useful lesson is to decouple the optimization objective from hard engineering constraints (GPU load balancing). Do not sacrifice modeling accuracy for secondary engineering metrics.</td>
    </tr>
    <tr>
      <td><code>#057</code></td>
      <td><strong><a href="https://arxiv.org/abs/2104.09864" target="_blank" rel="noopener">RoFormer: Enhanced Transformer with Rotary Position Embedding</a></strong></td>
      <td>Jianlin Su et al. (RoFormer Authors)</td>
      <td>Introduces rotary positional encoding (RoPE): complex inner products and two-dimensional orthogonal rotation matrices encode relative position directly into the inner product of Q and K, making the dot product depend only on relative displacement n-m.</td>
      <td>Geometry and complex algebra come together beautifully here: you should be able to derive the formula < R_m q, R_n k> = < q, R_{n-m} k> by hand in one go. Phase modulation of complex audio STFT spectra uses the same machinery.</td>
    </tr>
    <tr>
      <td><code>#058</code></td>
      <td><strong><a href="https://arxiv.org/abs/2108.12409" target="_blank" rel="noopener">Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation</a></strong></td>
      <td>Ofir Press, Noah A. Smith, Mike Lewis (UW / Meta AI, ICLR)</td>
      <td>Introduces ALiBi: it drops all explicit positional embeddings and adds a static negative bias -m*(i-j), proportional to token distance, directly to attention scores. This enables extrapolation to unseen longer contexts without fine-tuning.</td>
      <td>A minimal but effective design. The negative linear bias amounts to adding Laplace-prior decay to historical information, making time decay monotonic and stable when extrapolating to long tracks.</td>
    </tr>
    <tr>
      <td><code>#059</code></td>
      <td><strong><a href="https://arxiv.org/abs/2309.00071" target="_blank" rel="noopener">YaRN: Efficient Context Window Extension of Large Language Models</a></strong></td>
      <td>Shouyuan Chen et al. (Nous Research, ICLR)</td>
      <td>Introduces YaRN: it splits positional interpolation into high-frequency preservation (local sensitivity), low-frequency linear interpolation, and nonuniform mid-frequency modulation, adding an attention-entropy temperature compensation factor for lossless 2x-16x context extension.</td>
      <td>The theoretical foundation of modern state space models (SSM). Orthogonal polynomial bases compress memory of continuous-time signals for efficient long-range context tracking.</td>
    </tr>
    <tr>
      <td><code>#060</code></td>
      <td><strong><a href="https://arxiv.org/abs/2306.15595" target="_blank" rel="noopener">Extending Context Window of Large Language Models via Positional Interpolation</a></strong></td>
      <td>Shoubhik Debnath et al. (Meta AI)</td>
      <td>Proves that linearly scaling position indices by S times gives tighter interpolation error bounds than direct extrapolation, stretching the maximum positional-encoding range directly into the convex hull covered during training.</td>
      <td>A basic conclusion of convex analysis: interpolation within a bounded compact set has bounded error; extrapolation diverges exponentially with distance. When designing for generalization, try to place the problem within the interpolation range.</td>
    </tr>
    <tr>
      <td><code>#061</code></td>
      <td><strong><a href="https://arxiv.org/abs/1607.06450" target="_blank" rel="noopener">Layer Normalization</a></strong></td>
      <td>Jimmy Lei Ba, Jamie Ryan Kiros, Geoffrey E. Hinton (Toronto)</td>
      <td>Introduces layer normalization (LayerNorm): it computes the mean and variance across hidden dimensions for each feature component of a single sample, then normalizes. The Batch dimension is no longer necessary.</td>
      <td>This is what lets Transformers handle variable-length sequences and perform streaming single-sample inference. Z-score normalization can also normalize loudness dynamic range in an audio feature pipeline in real time.</td>
    </tr>
    <tr>
      <td><code>#062</code></td>
      <td><strong><a href="https://arxiv.org/abs/1910.07467" target="_blank" rel="noopener">Root Mean Square Layer Normalization</a></strong></td>
      <td>Biao Zhang & Rico Sennrich (Edinburgh, NeurIPS)</td>
      <td>Introduces RMSNorm: it proves that mean centering in LayerNorm adds little regularization benefit. Root-mean-square normalization alone maintains scale invariance and saves 7%-50% of normalization compute overhead.</td>
      <td>Standard in LLaMA, Mistral, and DeepSeek. In audio, root mean square (RMS) already corresponds to actual acoustic power, so the two sides measure the same quantity.</td>
    </tr>
    <tr>
      <td><code>#063</code></td>
      <td><strong><a href="https://arxiv.org/abs/1512.03385" target="_blank" rel="noopener">Deep Residual Learning for Image Recognition</a></strong></td>
      <td>Kaiming He et al. (Microsoft Research, CVPR Best Paper)</td>
      <td>Introduces the identity-mapping Residual Connection y = x + F(x), and derives through backpropagation how gradients can pass directly through deep networks, easing vanishing gradients.</td>
      <td>Identity Mapping eases gradient degradation in deep networks, making thousand-layer networks trainable.</td>
    </tr>
    <tr>
      <td><code>#064</code></td>
      <td><strong><a href="https://arxiv.org/abs/2203.00555" target="_blank" rel="noopener">DeepNet: Scaling Transformers to 1,000 Layers</a></strong></td>
      <td>Hongyu Wang et al. (Microsoft Research)</td>
      <td>Analyzes how variance accumulates as Pre-LN and Post-LN networks deepen, and gives the DeepNorm initialization scheme, pushing Transformer depth to 1000 layers without training oscillations.</td>
      <td>This paper carefully derives how matrix variance propagates layer by layer through a network. In deep networks without normalization layers, a scaling constant alpha can stabilize forward-activation magnitudes.</td>
    </tr>
    <tr>
      <td><code>#065</code></td>
      <td><strong><a href="https://arxiv.org/abs/2002.05202" target="_blank" rel="noopener">GLU Variants Improve Transformer</a></strong></td>
      <td>Noam Shazeer (Google Brain)</td>
      <td>Systematically compares gated linear units (GLU) in feed-forward networks, showing that Swish-based SwiGLU(x) = (xW * swish(xV)) W2 outperforms classic ReLU/GELU in both convergence speed and final perplexity.</td>
      <td>The paper fully derives where the hidden dimension intermediate_size = floor(2/3 * 4d) comes from. Multiplying two channels amounts to adding low-order cross terms to the model.</td>
    </tr>
    <tr>
      <td><code>#066</code></td>
      <td><strong><a href="https://arxiv.org/abs/2201.11903" target="_blank" rel="noopener">Chain-of-Thought Prompting Elicits Reasoning in Large Language Models</a></strong></td>
      <td>Jason Wei et al. (Google Research, NeurIPS)</td>
      <td>Shows that writing intermediate steps before the answer lets an autoregressive model break complex search problems into step-by-step local decisions, bringing out multistep reasoning abilities.</td>
      <td>Computational complexity makes this clearer: each token's forward pass performs fixed-depth computation. Chain of thought (CoT) trades time for depth by extending the available number of serial steps.</td>
    </tr>
    <tr>
      <td><code>#067</code></td>
      <td><strong><a href="https://arxiv.org/abs/2203.11171" target="_blank" rel="noopener">Self-Consistency Improves Chain of Thought Reasoning in Language Models</a></strong></td>
      <td>Xuezhi Wang et al. (Google Research, ICLR)</td>
      <td>Introduces Self-Consistency sampling: choose the maximum marginal-probability result or the majority vote across multiple reasoning paths, using Monte Carlo sampling to improve accuracy on complex reasoning tasks.</td>
      <td>The mathematical source for module 17's core code. When an audio decision is uncertain, sample transition parameters repeatedly, perform kernel density estimation (KDE), and choose the peak as the most stable option.</td>
    </tr>
    <tr>
      <td><code>#068</code></td>
      <td><strong><a href="https://arxiv.org/abs/2305.10601" target="_blank" rel="noopener">Tree of Thoughts: Deliberate Problem Solving with Large Language Models</a></strong></td>
      <td>Shunyu Yao et al. (Princeton / Google DeepMind, NeurIPS)</td>
      <td>Extends linear chains of thought into tree-structured state-space search, combining heuristic evaluation, breadth-first search (BFS), and depth-first backtracking (DFS) for cross-step lookahead and self-correction.</td>
      <td>Classic graph search reused in language models. For continuous DJ mixing, map the keys and beats of the next few songs onto a graph and search for a transition sequence with minimal overall energy fluctuations.</td>
    </tr>
    <tr>
      <td><code>#069</code></td>
      <td><strong><a href="https://arxiv.org/abs/2305.20050" target="_blank" rel="noopener">Let's Verify Step by Step</a></strong></td>
      <td>Hunter Lightman et al. (OpenAI)</td>
      <td>Systematically compares outcome supervision (ORM) and process supervision (PRM), showing that explicitly verifying and scoring each logical step suppresses hallucination very efficiently and supports expanded search.</td>
      <td>The same logic applies to marking mathematical proofs: you cannot just look at the final Q.E.D. If an intermediate step has a logical gap, the whole solution is wrong. Audio synthesis pipelines likewise need stepwise continuity checks for every time slice.</td>
    </tr>
    <tr>
      <td><code>#070</code></td>
      <td><strong><a href="https://openai.com/index/learning-to-reason-with-llms/" target="_blank" rel="noopener">Learning to Reason with LLMs (OpenAI o1 System Card)</a></strong></td>
      <td>OpenAI Reasoning Research Team</td>
      <td>Gives a new scaling law for Test-Time Compute: reinforcement learning lets models learn reflection, trial-and-error backtracking, and verification for themselves, reaching human PhD level on mathematics competitions and advanced programming tasks.</td>
      <td>The starting point of the reasoning-model era. Chain-of-thought length can adapt to problem difficulty, and reinforcement learning becomes central to post-training algorithms.</td>
    </tr>
    <tr>
      <td><code>#071</code></td>
      <td><strong><a href="https://arxiv.org/abs/2501.12948" target="_blank" rel="noopener">DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning</a></strong></td>
      <td>DeepSeek-AI</td>
      <td>Shows that, from a zero-foundation cold start, large-scale GRPO reinforcement learning using only a rule-based verifiable reward function (Rule-Based Accuracy & Format Reward) can naturally produce deep thinking and spontaneous backtracking.</td>
      <td>There is no longer a need to rely on expensive human preference labels: as long as the criteria are objectively computable (audio-energy conservation formulas and hard no-clipping constraints both count), reinforcement learning can improve the policy automatically.</td>
    </tr>
    <tr>
      <td><code>#072</code></td>
      <td><strong><a href="https://arxiv.org/abs/2103.00020" target="_blank" rel="noopener">Learning Transferable Visual Representations From Natural Language Supervision</a></strong></td>
      <td>Alec Radford et al. (OpenAI, CLIP)</td>
      <td>Introduces dual-encoder contrastive learning (InfoNCE Loss): text and images are projected onto a shared normalized hypersphere, increasing positive-pair inner products and pushing negative pairs apart, with strong zero-shot generalization.</td>
      <td>A template for multimodal contrastive learning: a dual-encoder network plus symmetric cross-entropy aligns text and images in one vector space using large amounts of data.</td>
    </tr>
    <tr>
      <td><code>#073</code></td>
      <td><strong><a href="https://arxiv.org/abs/2212.04356" target="_blank" rel="noopener">Robust Speech Recognition via Large-Scale Weak Supervision</a></strong></td>
      <td>Alec Radford et al. (OpenAI, Whisper)</td>
      <td>Trains a standard encoder-decoder Transformer on 680,000 hours of noisy weakly supervised audio. Without CTC or a dedicated acoustic model, it still achieves strong cross-language and noise-robust performance.</td>
      <td>A representative work in large-scale end-to-end speech transcription. Its encoder-decoder causal autoregressive structure later became standard for sequence recognition.</td>
    </tr>
    <tr>
      <td><code>#074</code></td>
      <td><strong><a href="https://arxiv.org/abs/2210.13438" target="_blank" rel="noopener">High Fidelity Neural Audio Compression</a></strong></td>
      <td>Alexandre Défossez et al. (Meta FAIR, EnCodec)</td>
      <td>Introduces EnCodec: convolutional autoencoders, Residual Vector Quantization (RVQ), and a multiscale STFT discriminator separate continuous audio into discrete Tokens at an extremely low bitrate.</td>
      <td>A representative work in residual vector quantization (RVQ): multistage hierarchical codebooks compress high-dimensional continuous signals into compact discrete Tokens.</td>
    </tr>
    <tr>
      <td><code>#075</code></td>
      <td><strong><a href="https://arxiv.org/abs/2306.05284" target="_blank" rel="noopener">Simple and Controllable Music Generation</a></strong></td>
      <td>Jade Copet et al. (Meta FAIR, MusicGen)</td>
      <td>Introduces Delay Pattern Modeling: time-offset rearrangement of multiple RVQ codebooks lets an autoregressive language model generate several code streams simultaneously in a single step, avoiding the exponential latency of hierarchical tree-shaped generation.</td>
      <td>A typical method for arranging multiple code streams with time offsets, exactly isomorphic to the overlapping two-track mixture when crossfading two songs.</td>
    </tr>
    <tr>
      <td><code>#076</code></td>
      <td><strong><a href="https://arxiv.org/abs/2306.15687" target="_blank" rel="noopener">Voicebox: Text-Guided Multilingual Universal Speech Generation at Scale</a></strong></td>
      <td>Matthew Le et al. (Meta FAIR)</td>
      <td>Successfully extends continuous Flow Matching to large-scale audio generation, using an optimal transport velocity field to achieve fidelity and smooth editing beyond traditional autoregressive architectures.</td>
      <td>A reference approach for continuous-waveform interpolation: solving ordinary differential equations in continuous space is smoother than autoregressive decoding of discrete Tokens and has no accumulated quantization noise.</td>
    </tr>
    <tr>
      <td><code>#077</code></td>
      <td><strong><a href="https://arxiv.org/abs/2302.13971" target="_blank" rel="noopener">LLaMA: Open and Efficient Foundation Language Models</a></strong></td>
      <td>Hugo Touvron et al. (Meta FAIR)</td>
      <td>A milestone for open-source large models, establishing the standard modern LLM setup: Pre-normalization (RMSNorm), SwiGLU activations, and RoPE rotary positional encoding. It also shows that sufficiently trained small models can beat larger ones.</td>
      <td>A common base for hands-on experiments. Focus on how its configuration hyperparameters (hidden_size, intermediate_size, num_heads) scale together.</td>
    </tr>
    <tr>
      <td><code>#078</code></td>
      <td><strong><a href="https://arxiv.org/abs/2307.09288" target="_blank" rel="noopener">Llama 2: Open Foundation and Fine-Tuned Chat Models</a></strong></td>
      <td>Hugo Touvron et al. (Meta FAIR)</td>
      <td>Switches the 70B model to grouped-query attention (GQA) and discloses the complete industrial workflow for mixed precision pretraining, dual-reward-model RLHF, rejection sampling, and safety red-team/blue-team adversarial testing.</td>
      <td>A main reference for alignment and fine-tuning in module 07: the report explains in detail how to go from a forward-pass output to a reliable, safe industrial-grade system.</td>
    </tr>
    <tr>
      <td><code>#079</code></td>
      <td><strong><a href="https://arxiv.org/abs/2407.21783" target="_blank" rel="noopener">The Llama 3 Herd of Models</a></strong></td>
      <td>Meta AI Research Team</td>
      <td>Discloses the full engineering picture of the huge 405B dense model: pretraining data proportions for 15T Tokens, long-context extrapolation (RoPE base 500k), a 128k tiktoken vocabulary, and full-stack software/hardware fault-tolerant communication protocols.</td>
      <td>An engineering white paper for modern large-model training. The appendix's details on synthetic-data cleaning and distillation across model tiers are the best reference for building high-quality data.</td>
    </tr>
    <tr>
      <td><code>#080</code></td>
      <td><strong><a href="https://arxiv.org/abs/2010.11929" target="_blank" rel="noopener">An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale</a></strong></td>
      <td>Alexey Dosovitskiy et al. (Google Research Brain, ICLR)</td>
      <td>Introduces the vision Transformer (ViT): it splits a 2D image into a sequence of 16x16 patches, linearly embeds them as input, and shows that with enough data a pure Transformer can overcome the inductive bias of convolution.</td>
      <td>A milestone for pure Transformers in vision: linear patch slices plus positional encoding are enough to replace convolution.</td>
    </tr>
  </tbody>
</table>

<h4>1.3 Pillar three - Training dynamics (40 works on scaling laws, optimizer geometry, mixed precision, and alignment RL)</h4>
<p>
  Training large models is not a matter of luck. It means solving a stochastic dynamical system on a high-dimensional nonconvex manifold. This pillar runs from compute-optimal scaling laws (Chinchilla) and maximal update parametrization (muP) to mixed precision numerical theory and direct preference optimization (DPO/GRPO).
</p>
<table class="tbl small">
  <thead><tr><th>No.</th><th>Paper / Course / Report</th><th>Institution / Author</th><th>Key mathematical and engineering conclusions</th><th>Key mathematics and reading insights</th></tr></thead>
  <tbody>
    <tr>
      <td><code>#081</code></td>
      <td><strong><a href="https://arxiv.org/abs/2001.08361" target="_blank" rel="noopener">Scaling Laws for Neural Language Models</a></strong></td>
      <td>Jared Kaplan et al. (OpenAI / Johns Hopkins)</td>
      <td>First identifies power-law scaling across 6 orders of magnitude: cross-entropy loss follows a highly accurate power-law relationship with model parameter count N, dataset size D, and compute C, L ~ N^{-alpha_N}, guiding budget allocation at very large scales.</td>
      <td>Asymptotic Analysis in engineering: when planning compute experiments, first sweep parameters at a small scale and determine the power-law exponent. Do not start by burning GPU time.</td>
    </tr>
    <tr>
      <td><code>#082</code></td>
      <td><strong><a href="https://arxiv.org/abs/2203.15556" target="_blank" rel="noopener">Training Compute-Optimal Large Language Models</a></strong></td>
      <td>Jordan Hoffmann et al. (DeepMind, Chinchilla)</td>
      <td>Corrects experimental bias in Kaplan's law and gives the compute-optimal ratio under a fixed compute budget: parameter count N and training Token count D should grow together, with the optimum roughly satisfying D ? 20N. This establishes the Chinchilla compute-optimal frontier.</td>
      <td>The theoretical source for hand calculations of parameter-to-Token ratios in module 05. When data is limited, do not just keep adding parameters.</td>
    </tr>
    <tr>
      <td><code>#083</code></td>
      <td><strong><a href="https://arxiv.org/abs/2010.14701" target="_blank" rel="noopener">Scaling Laws for Autoregressive Generative Modeling</a></strong></td>
      <td>Tom Henighan et al. (Anthropic)</td>
      <td>Extends autoregressive scaling laws to multiple modalities (images, audio, text, and video), showing that power-law scaling is a universal mathematical rule for autoregressive models compressing the entropy of various types of disordered information.</td>
      <td>You can confidently apply it to generation of discrete audio sequences too: whether the input is natural text or Tokens of musical waveforms, loss follows a power law when training uses autoregressive compression.</td>
    </tr>
    <tr>
      <td><code>#084</code></td>
      <td><strong><a href="https://arxiv.org/abs/2210.14891" target="_blank" rel="noopener">Broken Neural Scaling Laws</a></strong></td>
      <td>Ethan Caballero et al. (MILA, ICLR)</td>
      <td>Introduces generalized S-shaped curves (Smoothly-broken Power Laws) to accurately explain abrupt phase transitions, saturation plateaus, and multistage scaling behavior on particular tasks.</td>
      <td>Power laws in real data often have bends. As a fade-in/fade-out model approaches the critical point of energy conservation, its metrics show a nonlinear step.</td>
    </tr>
    <tr>
      <td><code>#085</code></td>
      <td><strong><a href="https://arxiv.org/abs/2303.08774" target="_blank" rel="noopener">GPT-4 Technical Report</a></strong></td>
      <td>OpenAI</td>
      <td>Demonstrates Predictable Scaling: small models using one-thousandth or even one-ten-thousandth of the compute can predict the full GPT-4's final loss and coding pass rate fairly accurately on logarithmic axes.</td>
      <td>What Big Science engineering looks like: extrapolate from small scales to predict a large system's behavior, rather than tuning parameters by luck.</td>
    </tr>
    <tr>
      <td><code>#086</code></td>
      <td><strong><a href="https://arxiv.org/abs/1412.6980" target="_blank" rel="noopener">Adam: A Method for Stochastic Optimization</a></strong></td>
      <td>Diederik P. Kingma & Jimmy Ba (Amsterdam / Toronto, ICLR)</td>
      <td>Introduces the Adam optimizer: it combines first-order momentum (expected direction) with second-order uncentered momentum (coordinate-adaptive scale adjustment), dividing by sqrt(v_t)+epsilon to adaptively correct anisotropic curvature along coordinate axes.</td>
      <td>You should be able to derive the Bias Correction formula 1/(1-beta^t) for first and second moments yourself. At the start of training, it prevents step sizes from going out of control due to zero initialization.</td>
    </tr>
    <tr>
      <td><code>#087</code></td>
      <td><strong><a href="https://arxiv.org/abs/1711.05101" target="_blank" rel="noopener">Decoupled Weight Decay Regularization</a></strong></td>
      <td>Ilya Loshchilov & Frank Hutter (Freiburg, ICLR, AdamW)</td>
      <td>Points out that classic L2 regularization and actual weight decay are mathematically inequivalent in adaptive gradient algorithms. It explicitly decouples weight decay from gradient updates, becoming the standard optimizer for almost all Transformer training.</td>
      <td>A useful interview question: why does directly adding weight decay after gradient normalization under-decay large-gradient components? The answer is in the AdamW update equation.</td>
    </tr>
    <tr>
      <td><code>#088</code></td>
      <td><strong><a href="https://arxiv.org/abs/2203.03466" target="_blank" rel="noopener">Tensor Programs V: Tuning Large Neural Networks via Maximal Update Parametrization</a></strong></td>
      <td>Greg Yang et al. (Microsoft Research)</td>
      <td>Introduces maximal update parametrization (muP): it keeps each layer's activation changes and weight-gradient update scales at Theta(1) in the infinite-width limit, enabling optimal hyperparameters (such as learning rate) found on small models to transfer directly to huge models at zero cost.</td>
      <td>Infinite-width limits and operator algebra applied to large models: a learning rate tuned on a small model can transfer straight to a large one, saving repeated hyperparameter sweeps.</td>
    </tr>
    <tr>
      <td><code>#089</code></td>
      <td><strong><a href="https://arxiv.org/abs/2010.01412" target="_blank" rel="noopener">Sharpness-Aware Minimization for Efficiently Improving Generalization</a></strong></td>
      <td>Pierre Foret et al. (Google Research, ICLR, SAM)</td>
      <td>Introduces sharpness-aware minimization (SAM): instead of only seeking minima with low training loss, it uses the minimax game min_w max_{||epsilon||<=rho} L(w+epsilon) to find flat minima, lowering the Hessian's spectral norm and improving generalization.</td>
      <td>A typical use of curvature control. With very little audio fine-tuning data, SAM can stop a model from falling into sharp local minima and reduce overfitting to a few transition features.</td>
    </tr>
    <tr>
      <td><code>#090</code></td>
      <td><strong><a href="https://arxiv.org/abs/2110.02861" target="_blank" rel="noopener">8-bit Optimizers via Block-wise Quantization</a></strong></td>
      <td>Tim Dettmers et al. (Washington, ICLR)</td>
      <td>Introduces blockwise 8-bit AdamW and paged-optimizer memory swapping: it nonuniformly quantizes the first- and second-moment states, which take the largest share of VRAM, to 8-bit. VRAM use falls by about 75% while the optimization trajectory stays unchanged.</td>
      <td>Methods like this determine whether single-GPU fine-tuning will run at all. Its VRAM savings rest on how quantiles of nonlinear floating-point distributions are divided. With it, Colab's free T4 can do work that would otherwise need an A100.</td>
    </tr>
    <tr>
      <td><code>#091</code></td>
      <td><strong><a href="https://arxiv.org/abs/2204.02311" target="_blank" rel="noopener">PaLM: Scaling Language Modeling with Pathways</a></strong></td>
      <td>Aakanksha Chowdhery et al. (Google Research, JMLR)</td>
      <td>Discloses the full training process for the huge 540B model in detail. It gives the first deep analysis of the root causes of sudden Loss Spikes, proposing engineering tactics that combine dynamic rollback and skipping abnormal data with Adafactor optimization.</td>
      <td>A practical guide to diagnosing numerical collapse. When unexplained NaN / Inf or exploding gradients appear, do not rush to reset the weights. Check the spectral radius and the singular values of the current batch.</td>
    </tr>
    <tr>
      <td><code>#092</code></td>
      <td><strong><a href="https://arxiv.org/abs/2203.05482" target="_blank" rel="noopener">Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy Without Increasing Inference Time</a></strong></td>
      <td>Mitchell Wortsman et al. (Washington, ICML)</td>
      <td>Finds that model weights fine-tuned from the same pretrained base with different hyperparameters lie in the same basin. A simple convex linear combination of their parameters (Uniform/Greedy Soup) reliably beats the best individual model.</td>
      <td>A classic work on model merging: fine-tuned weights can be added, subtracted, and interpolated in parameter space.</td>
    </tr>
    <tr>
      <td><code>#093</code></td>
      <td><strong><a href="https://arxiv.org/abs/1803.03635" target="_blank" rel="noopener">The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks</a></strong></td>
      <td>Jonathan Frankle & Michael Carbin (MIT, ICLR Best Paper)</td>
      <td>The lottery ticket hypothesis: a dense randomly initialized network contains subnetworks (winning tickets) that, when retrained separately with their initial weights, can match or even exceed the original performance using a fraction of its parameters.</td>
      <td>The point of overparameterization is not that every weight contributes, but that it leaves enough intersection probability for searching high-dimensional random subspaces.</td>
    </tr>
    <tr>
      <td><code>#094</code></td>
      <td><strong><a href="https://arxiv.org/abs/2211.10438" target="_blank" rel="noopener">SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models</a></strong></td>
      <td>Guangxuan Xiao et al. (MIT / Meta, ICML)</td>
      <td>Finds systematic Outlier Channels in activation tensors. Equivalent invertible diagonal transformations W_new = diag(s) * W, X_new = X * diag(s)^{-1} move quantization difficulty from activations to weights, enabling high-accuracy W8A8 quantization.</td>
      <td>A clean equivalent change of basis in linear algebra: a simple matrix similarity transformation resolves a numerical-representation problem. A foundation for quantization theory in module 08.</td>
    </tr>
    <tr>
      <td><code>#095</code></td>
      <td><strong><a href="https://arxiv.org/abs/1710.03740" target="_blank" rel="noopener">Mixed Precision Training</a></strong></td>
      <td>Paulius Micikevicius et al. (NVIDIA / Baidu, ICLR)</td>
      <td>Establishes the three pillars of modern deep-learning mixed precision: keep an FP32 master copy of weights, use dynamic Loss Scaling to prevent gradient underflow, and compute matrix multiplication in FP16 on Tensor Cores while accumulating in FP32.</td>
      <td>The original definition of the mixed precision mechanism in module 05. Be clear about how IEEE 754 half precision's 10-bit mantissa and 5-bit exponent determine its numerical dynamic range.</td>
    </tr>
    <tr>
      <td><code>#096</code></td>
      <td><strong><a href="https://ieeexplore.ieee.org/document/8944061" target="_blank" rel="noopener">Bfloat16 Processing for Neural Networks</a></strong></td>
      <td>Neil Burgess et al. (Arm / NVIDIA / Intel, IEEE)</td>
      <td>Analyzes the hardware architecture advantages of BF16 (8-bit exponent + 7-bit mantissa): its dynamic range matches FP32 ([-10^38, 10^38]), removing the need for cumbersome Loss Scaling during training.</td>
      <td>The hardware-level reason modern large-model fine-tuning prefers BF16 over FP16 is here. Numerically sensitive audio computations are also less likely to have gradients underflow to zero.</td>
    </tr>
    <tr>
      <td><code>#097</code></td>
      <td><strong><a href="https://arxiv.org/abs/2209.05433" target="_blank" rel="noopener">FP8 Formats for Deep Learning</a></strong></td>
      <td>Paulius Micikevicius et al. (NVIDIA / Arm / Intel)</td>
      <td>Defines 8-bit floating-point standards: E4M3 (forward activations and weights, high precision) and E5M2 (backward gradients, wide dynamic range), combined with Delayed Scaling to double compute throughput.</td>
      <td>The low-precision floating-point standard on Hopper / Blackwell. Use it in post-training and large-scale feature extraction to reach the compute ceiling of Tensor Cores.</td>
    </tr>
    <tr>
      <td><code>#098</code></td>
      <td><strong><a href="https://arxiv.org/abs/2310.10537" target="_blank" rel="noopener">Microscaling Formats for Deep Learning (MXFP4 / MXFP6 / MXFP8)</a></strong></td>
      <td>Bita Darvish Rouhani et al. (Microsoft / AMD / NVIDIA / OCP)</td>
      <td>The Open Compute Project (OCP) microscaling format standard: a small block (such as 32 elements) shares one scaling factor, allowing base elements to compress to 4-bit / 6-bit floating point with almost no loss of accuracy.</td>
      <td>Lightweight on-device inference is moving toward this standard. It is useful when designing embedded acoustic processors.</td>
    </tr>
    <tr>
      <td><code>#099</code></td>
      <td><strong><a href="https://arxiv.org/abs/1706.03741" target="_blank" rel="noopener">Deep Reinforcement Learning from Human Preferences</a></strong></td>
      <td>Paul F. Christiano, Jan Leike et al. (OpenAI / DeepMind, NeurIPS)</td>
      <td>Frees reinforcement learning reward functions from discrete hand-written rules, replacing them with paired human comparison feedback. A Bradley-Terry preference model estimates the latent reward function, building the underlying theoretical framework of modern RLHF.</td>
      <td>The alignment revolution based on direct preference optimization. Skip complex reward models and PPO reinforcement learning, and fit human preferences directly with a closed-form cross-entropy solution.</td>
    </tr>
    <tr>
      <td><code>#100</code></td>
      <td><strong><a href="https://arxiv.org/abs/2203.02155" target="_blank" rel="noopener">Training Language Models to Follow Instructions with Human Feedback</a></strong></td>
      <td>Long Ouyang et al. (OpenAI, InstructGPT / NeurIPS)</td>
      <td>Introduces the complete three-stage industrial alignment pipeline: supervised fine-tuning (SFT) -> reward model training (RM) -> proximal policy optimization (PPO), showing that smaller aligned models decisively beat huge unaligned base models.</td>
      <td>The standard reference for the three-stage post-training pipeline. Read this to see how the KL constraint beta * D_KL(pi_theta || pi_ref) anchors the policy near the reference model.</td>
    </tr>
    <tr>
      <td><code>#101</code></td>
      <td><strong><a href="https://arxiv.org/abs/2305.18290" target="_blank" rel="noopener">Direct Preference Optimization: Your Language Model is Secretly a Reward Model</a></strong></td>
      <td>Rafael Rafailov et al. (Stanford, NeurIPS Best Paper)</td>
      <td>Introduces direct preference optimization (DPO): a closed-form change of variables in the Bradley-Terry likelihood expresses implicit rewards through the log ratio of the current policy to the reference policy, removing the need for an explicit reward model and PPO sampling.</td>
      <td>The theoretical core of module 07 and experiment E5. You should be able to simplify the PPO objective into the DPO loss step by step on scrap paper.</td>
    </tr>
    <tr>
      <td><code>#102</code></td>
      <td><strong><a href="https://arxiv.org/abs/2402.03300" target="_blank" rel="noopener">DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models</a></strong></td>
      <td>Zhihong Shao et al. (DeepSeek-AI, GRPO)</td>
      <td>Introduces group relative policy optimization (GRPO): it removes PPO's large Critic Network, instead sampling a group of outputs for the same input and computing relative advantages (Normalized Advantage) within the group. This saves an entire value network's weights and optimizer states and makes training more stable.</td>
      <td>The core engine for reinforcement learning in mathematics and verifiable reasoning (such as DeepSeek-R1): normalization with the group mean and variance directly removes baseline-estimation error.</td>
    </tr>
    <tr>
      <td><code>#103</code></td>
      <td><strong><a href="https://arxiv.org/abs/2402.01306" target="_blank" rel="noopener">KTO: Model Alignment as Prospect Theoretic Optimization</a></strong></td>
      <td>Kawin Ethayarajh et al. (Stanford / Contextual AI, ICML)</td>
      <td>Based on Kahneman-Tversky Prospect Theory: people dislike losses more than they enjoy gains. It introduces KTO, an alignment algorithm requiring only individual positive/negative binary labels rather than paired preferences.</td>
      <td>A fairly natural combination of behavioral economics and applied mathematics. If you only have individual feedback such as skipping a song (negative) or looping one song (positive), KTO is the easiest way to tune fades.</td>
    </tr>
    <tr>
      <td><code>#104</code></td>
      <td><strong><a href="https://arxiv.org/abs/2402.14740" target="_blank" rel="noopener">Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback</a></strong></td>
      <td>Arash Ahmadian et al. (Cohere For AI)</td>
      <td>Introduces RLOO (REINFORCE Leave-One-Out): it returns to classic likelihood-ratio policy gradients, using the leave-one-out mean of other samples in the group as an unbiased baseline to remove variance. It shows that a simple baseline can fully match complex PPO in offline alignment.</td>
      <td>A teaching example of Variance Reduction: read its algebraic derivation to see how an unbiased estimator is constructed.</td>
    </tr>
    <tr>
      <td><code>#105</code></td>
      <td><strong><a href="https://arxiv.org/abs/1503.02531" target="_blank" rel="noopener">Distilling the Knowledge in a Neural Network</a></strong></td>
      <td>Geoffrey Hinton, Oriol Vinyals, Jeff Dean (Google, NIPS Workshop)</td>
      <td>Foundational work in knowledge distillation: a temperature factor T softens the teacher model's output Softmax distribution, explicitly passing back Dark Knowledge (the relative geometric probabilities among nontarget classes) to guide the student network's learning.</td>
      <td>The theoretical source for module 16. At high enough temperature, the cross-entropy loss gradient approaches mean squared error (MSE) for small log ratios, making clear why soft-target distillation works.</td>
    </tr>
    <tr>
      <td><code>#106</code></td>
      <td><strong><a href="https://arxiv.org/abs/1606.07947" target="_blank" rel="noopener">Sequence-Level Knowledge Distillation</a></strong></td>
      <td>Yoon Kim & Alexander M. Rush (Harvard, EMNLP)</td>
      <td>Extends distillation from single-token probability distributions to full-sentence trajectory sequences: the teacher model uses Beam Search to generate full-sentence pseudo-labels for student training, breaking autoregressive Exposure Bias.</td>
      <td>A methodological precursor to large-model pretraining on synthetic data (such as the Phi series). For audio transitions, first use a high-spec offline algorithm to generate globally optimal transition paths, then train a lightweight real-time model on them.</td>
    </tr>
    <tr>
      <td><code>#107</code></td>
      <td><strong><a href="https://arxiv.org/abs/2306.08543" target="_blank" rel="noopener">Knowledge Distillation of Large Language Models</a></strong></td>
      <td>Yuxian Gu et al. (Tsinghua, ICLR, MiniLLM)</td>
      <td>Reveals that standard forward KL divergence causes Mode-Averaging and low-quality hallucinations in student models. It proposes Reverse KL divergence to force students to focus precisely on a single high-density mode (Mode-Seeking).</td>
      <td>Provides empirical evidence for the difference between forward and reverse KL divergence in functional extrema (coverage versus focus). It also explains why generative models produce muddy, indistinct noise.</td>
    </tr>
    <tr>
      <td><code>#108</code></td>
      <td><strong><a href="https://arxiv.org/abs/2306.11644" target="_blank" rel="noopener">Textbooks Are All You Need</a></strong></td>
      <td>Suriya Gunasekar et al. (Microsoft Research, Phi-1)</td>
      <td>Shows that textbook-quality synthetic code and mathematics exercises let a small 1.3B-parameter model beat models a hundred times its size on specialist tests: data quality determines a model's intelligence density.</td>
      <td>Stop putting blind faith in data volume alone. For Charles's interdisciplinary research, building synthetic datasets with high-precision mathematical physics equations often works better than collecting lots of real audio with a low signal-to-noise ratio.</td>
    </tr>
    <tr>
      <td><code>#109</code></td>
      <td><strong><a href="https://arxiv.org/abs/2401.10020" target="_blank" rel="noopener">Self-Rewarding Language Models</a></strong></td>
      <td>Weizhe Yuan et al. (Meta FAIR / NYU, ICML)</td>
      <td>Introduces self-rewarding language models: during autoregressive iteration, the model itself judges and scores newly generated samples, iteratively building preference pairs for self-training and exploring the theoretical limits of Self-Improvement.</td>
      <td>When a model scores itself, how can this positive-feedback loop stay stable? The answer is still to keep an objective anchor, such as a physical invariant.</td>
    </tr>
    <tr>
      <td><code>#110</code></td>
      <td><strong><a href="https://arxiv.org/abs/2408.03314" target="_blank" rel="noopener">Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters</a></strong></td>
      <td>Charlie Snell et al. (UC Berkeley)</td>
      <td>Gives a Pareto tradeoff curve between Test-Time Compute and pretraining compute: adaptively allocating thinking compute by problem difficulty is more cost-effective than simply making the model bigger.</td>
      <td>The old idea of dynamic programming and adaptive resource allocation: use table lookups for simple audio passages, and call a deep model for iteration only on complex, unaligned passages.</td>
    </tr>
    <tr>
      <td><code>#111</code></td>
      <td><strong><a href="https://proceedings.neurips.cc/paper/2018/hash/3f19f5f1edd85d878445100f45c2612f-Paper.pdf" target="_blank" rel="noopener">Which Neural Net Architectures Give Rise to Exploding and Vanishing Gradients?</a></strong></td>
      <td>Boris Hanin (Princeton, NeurIPS)</td>
      <td>Uses random matrix products and Markov-chain limit theorems to rigorously calculate the expectation and variance of the input-output Jacobian norm for feed-forward networks of arbitrary depth, giving the critical initialization variance that prevents vanishing and exploding gradients.</td>
      <td>Measure and matrix geometry applied directly to deep networks: backpropagation stability is largely determined by the singular-value distribution of the Jacobian.</td>
    </tr>
    <tr>
      <td><code>#112</code></td>
      <td><strong><a href="https://arxiv.org/abs/1711.04623" target="_blank" rel="noopener">Three Factors Influencing Minima in SGD: Learning Rate, Batch Size, and Second-Order Dynamics</a></strong></td>
      <td>Stanislaw Jastrzebski et al. (NYU / Jagiellonian)</td>
      <td>Proposes that the noise ratio (Learning Rate / Batch Size) directly determines the diffusion radius of stochastic gradient dynamics in the Hessian's spectral space, revealing the intrinsic quantitative link between flat minima and generalization performance.</td>
      <td>Why do learning rate adjustments often need corresponding batch-size scaling (Linear / Square-root Scaling Rule)? This paper gives an intuitive explanation through geometric dynamics.</td>
    </tr>
    <tr>
      <td><code>#113</code></td>
      <td><strong><a href="https://arxiv.org/abs/1910.10683" target="_blank" rel="noopener">Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer</a></strong></td>
      <td>Colin Raffel et al. (Google Brain, JMLR, T5)</td>
      <td>A rare large-scale controlled-variable experiment (Ablation Study) in deep learning: it separately evaluates the contributions of the unsupervised objective, architecture type, and pretraining-data cleaning strategy to downstream transfer.</td>
      <td>A practical model of controlled experiments: change just one variable at a time, avoiding simultaneous changes that make it unclear which one deserves credit.</td>
    </tr>
    <tr>
      <td><code>#114</code></td>
      <td><strong><a href="https://arxiv.org/abs/2304.01373" target="_blank" rel="noopener">Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling</a></strong></td>
      <td>Stella Biderman et al. (EleutherAI, ICML)</td>
      <td>Releases all 154 training Checkpoints at multiple scales from 70M to 12B, along with the exact data-loading order, enabling direct reproduction when studying training dynamics.</td>
      <td>Follow the checkpoints to see at which step the model learns word-frequency statistics, at which step it learns syntactic rules, and when higher-order reasoning finally appears.</td>
    </tr>
    <tr>
      <td><code>#115</code></td>
      <td><strong><a href="https://arxiv.org/abs/2411.04330" target="_blank" rel="noopener">Scaling Laws for Precision: When Can We Train Low-Precision Models?</a></strong></td>
      <td>Arthur Douillard et al. (Hugging Face)</td>
      <td>Gives a unified analytic function for floating-point Precision Bits and compute-optimal scaling laws, quantitatively predicting the minimum extra data needed to compensate for accuracy losses under FP8 and FP4.</td>
      <td>Gives a quantitative formula for trading off compute against numerical precision. Use it to make choices when resources are tight.</td>
    </tr>
    <tr>
      <td><code>#116</code></td>
      <td><strong><a href="https://arxiv.org/abs/2210.10760" target="_blank" rel="noopener">Scaling Laws for Reward Model Overoptimization</a></strong></td>
      <td>Leo Gao et al. (OpenAI, ICML)</td>
      <td>Formally verifies Goodhart's Law in alignment: when a proxy metric (reward-model score) is overoptimized, its correlation with true objective human preferences first rises, then falls in an inverted-U collapse.</td>
      <td>A statistical warning worth remembering: when optimizing audio crossfades, focusing only on an algorithm's smoothness score can leave you with monotonous sound with no variation.</td>
    </tr>
    <tr>
      <td><code>#117</code></td>
      <td><strong><a href="https://arxiv.org/abs/2305.10589" target="_blank" rel="noopener">What Can Transformers Learn In-Context? A Mathematical Perspective</a></strong></td>
      <td>Zeyuan Allen-Zhu & Yuanzhi Li (Meta AI / CMU)</td>
      <td>Theoretically proves that pretrained self-attention implicitly implements gradient-descent operators and ridge-regression optimizers in the residual stream. In-context learning (ICL) is essentially performing meta-optimization.</td>
      <td>Forward self-attention can be equivalent to iterations of an optimization algorithm. This perspective gives a theoretical basis for gradient-free, context-adaptive transitions.</td>
    </tr>
    <tr>
      <td><code>#118</code></td>
      <td><strong><a href="https://arxiv.org/abs/2304.15004" target="_blank" rel="noopener">Are Emergent Abilities of Large Language Models an Illusion of the Metric?</a></strong></td>
      <td>Rylan Schaeffer, Brando Miranda, Sanmi Koyejo (Stanford, NeurIPS Best Paper)</td>
      <td>Uses a nonlinear metric-distortion theorem to prove that most so-called "emergent abilities" that seem to appear abruptly in large models are measurement illusions artificially created by discontinuous, nonsmooth evaluation metrics (such as accuracy step functions). Under continuous smooth metrics, abilities grow strictly monotonically and linearly.</td>
      <td>A methodological reference for large-model evaluation: fixed benchmarks risk leakage, so choose continuous metrics and examine multiple dimensions.</td>
    </tr>
    <tr>
      <td><code>#119</code></td>
      <td><strong><a href="https://arxiv.org/abs/1904.08779" target="_blank" rel="noopener">SpecAugment: A Simple Data Augmentation Method for Deep Learning Audio</a></strong></td>
      <td>Daniel S. Park et al. (Google Brain, Interspeech)</td>
      <td>Breaks with conventional time-domain data augmentation, directly applying random time-channel and frequency-channel Masking to Log-Mel Spectrograms, making acoustic models more robust to packet loss and formant shifts.</td>
      <td>Injects invariance in feature space with almost no extra compute, serving as a regularizer for continuous audio modeling.</td>
    </tr>
    <tr>
      <td><code>#120</code></td>
      <td><strong><a href="https://arc.net/folder/D2C17D16-6C40-47F5-82A1-039B64D92B60" target="_blank" rel="noopener">30 Recommended Readings in Machine Learning & Information Theory</a></strong></td>
      <td>Ilya Sutskever (OpenAI / SSI Co-founder)</td>
      <td>A core reading list personally selected by Ilya Sutskever, emphasizing an understanding of intelligence through first principles of Kolmogorov complexity, recurrent neural networks, and information compression.</td>
      <td>A reminder for anyone heading toward mathematics and frontier computing: thoroughly understanding the underlying axiomatic system is more useful than chasing ready-made application APIs.</td>
    </tr>
  </tbody>
</table>

<h4>1.4 Pillar four - Infrastructure and systems engineering (40 works on memory hierarchies, parallel sharding, operator fusion, and cluster networks)</h4>
<p>
  Without hardware, algorithms are just numbers on paper. From GPU SRAM tiling (FlashAttention) and virtual paging of the KV Cache (PagedAttention) to 1F1B pipeline scheduling and rail-optimized networks, this pillar is the physical foundation of modern large-scale AI.
</p>
<table class="tbl small">
  <thead><tr><th>No.</th><th>Paper / Course / Report</th><th>Institution / Author</th><th>Key mathematical and engineering conclusions</th><th>Key mathematics and reading insights</th></tr></thead>
  <tbody>
    <tr>
      <td><code>#121</code></td>
      <td><strong><a href="https://www.elsevier.com/books/computer-architecture/hennessy/978-0-12-811905-1" target="_blank" rel="noopener">Computer Architecture: A Quantitative Approach (6th Edition)</a></strong></td>
      <td>John L. Hennessy & David A. Patterson (Stanford / Berkeley, Turing Award)</td>
      <td>A Turing Award classic on computer architecture: Amdahl's Law, the Memory Wall, cache-coherence protocols, SIMD vector pipelines, and the Roofline Model.</td>
      <td>Distinguish Compute-bound from Memory-bound workloads: arithmetic intensity (FLOPs/Byte) determines where code gets stuck on a GPU.</td>
    </tr>
    <tr>
      <td><code>#122</code></td>
      <td><strong><a href="https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/" target="_blank" rel="noopener">NVIDIA Hopper Architecture In-Depth</a></strong></td>
      <td>NVIDIA Architecture Architecture Group</td>
      <td>Breaks down the core H100 architecture: fourth-generation Tensor Cores, the asynchronous Tensor Memory Accelerator (TMA), distributed shared memory (DSMEM), and dynamic floating-point format scaling in the Transformer Engine.</td>
      <td>The hardware foundation that lets FlashAttention-3 reach 80% peak utilization on Hopper. Look here to see how far software/hardware co-design can go.</td>
    </tr>
    <tr>
      <td><code>#123</code></td>
      <td><strong><a href="https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/" target="_blank" rel="noopener">NVIDIA Blackwell Architecture Whitepaper</a></strong></td>
      <td>NVIDIA</td>
      <td>Fits 208 billion transistors on a single chip. The second-generation Transformer Engine natively supports FP4 microscaling formats, and fifth-generation NVLink provides 1.8TB/s bidirectional interconnect bandwidth to build the NVL72 liquid-cooled rack supercomputer.</td>
      <td>Models that exceed one machine's VRAM are handled by joining machines into a rack with high-speed network switches. This is currently compute engineering at its largest scale.</td>
    </tr>
    <tr>
      <td><code>#124</code></td>
      <td><strong><a href="https://arxiv.org/abs/1704.04760" target="_blank" rel="noopener">In-Datacenter Performance Analysis of a Tensor Processing Unit</a></strong></td>
      <td>Norman P. Jouppi et al. (Google, ISCA)</td>
      <td>An architecture breakdown of Google's first tensor processing unit (TPU v1-v5e): a Systolic Array passes intermediate results directly through a grid of processing units, reducing memory-access power to a few percent of traditional architectures.</td>
      <td>A space-time picture of matrix multiplication flowing through a two-dimensional processing-unit grid. Also the hardware background for TPU-oriented JAX programming in module 06.</td>
    </tr>
    <tr>
      <td><code>#125</code></td>
      <td><strong><a href="https://arxiv.org/abs/1909.08053" target="_blank" rel="noopener">Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism</a></strong></td>
      <td>Mohammad Shoeybi et al. (NVIDIA)</td>
      <td>Introduces Tensor Parallelism (TP): self-attention Q/K/V weights use Column Parallel sharding, and the projection layer W_O uses Row Parallel sharding, requiring only one AllReduce collective communication in a forward pass.</td>
      <td>The core derivation for parallel sharding in module 06: you should be able to prove that column sharding followed by row sharding completes a self-attention block without intermediate communication.</td>
    </tr>
    <tr>
      <td><code>#126</code></td>
      <td><strong><a href="https://arxiv.org/abs/1906.02066" target="_blank" rel="noopener">PipeDream: Generalized Pipeline Parallelism for DNN Training</a></strong></td>
      <td>Deepak Narayanan et al. (Stanford / Microsoft Research, SOSP)</td>
      <td>Introduces the 1F1B (One Forward One Backward) pipeline-parallel scheduling strategy: alternate forward and backward microbatches to minimize the pipeline Bubble Ratio and greatly reduce the resident VRAM cost of activations.</td>
      <td>Queueing theory and discrete-event scheduling in practice: derive the bubble-ratio formula (p-1)/(m+p-1) yourself to understand how distributed systems hide latency.</td>
    </tr>
    <tr>
      <td><code>#127</code></td>
      <td><strong><a href="https://arxiv.org/abs/1910.02054" target="_blank" rel="noopener">ZeRO: Memory Optimizations Toward Training Trillion Parameter Models</a></strong></td>
      <td>Samyam Rajbhandari et al. (Microsoft, SC)</td>
      <td>Introduces the Zero Redundancy Optimizer (ZeRO): Stage 1 shards optimizer states (4x VRAM reduction), Stage 2 shards gradients (8x reduction), and Stage 3 shards model parameters (lossless linear scaling), breaking the single-GPU VRAM wall.</td>
      <td>The foundation for allocating VRAM in distributed training is in this paper. Derive the 16P VRAM formula (FP16 weights, gradients, and AdamW optimizer states) yourself.</td>
    </tr>
    <tr>
      <td><code>#128</code></td>
      <td><strong><a href="https://arxiv.org/abs/2304.11277" target="_blank" rel="noopener">PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel</a></strong></td>
      <td>Yanli Zhao et al. (Meta AI, VLDB)</td>
      <td>A high-performance implementation of industrial-grade fully sharded data parallel (FSDP) in the native PyTorch ecosystem: hierarchical communication overlap, forward Prefetching, and dynamic Activation Checkpointing combine huge scale with throughput.</td>
      <td>Today's main tool for open-source training. It uses AllGather around a layer's computation to collect weights, then releases them immediately afterward, keeping VRAM use constant.</td>
    </tr>
    <tr>
      <td><code>#129</code></td>
      <td><strong><a href="https://arxiv.org/abs/2105.04663" target="_blank" rel="noopener">GSPMD: General and Scalable Parallelization for ML Computation Graphs</a></strong></td>
      <td>Yuanzhong Xu et al. (Google, arXiv)</td>
      <td>Introduces a general automatic parallelization system based on tensor dimensions: declarative dimension-partition annotations (Mesh & PartitionSpec) let the compiler use pattern matching to insert communication primitives automatically, supporting complex combinations of one-dimensional to multidimensional parallelism.</td>
      <td>A key part of JAX AI Stack: algorithm code need not care how many accelerators sit underneath. Experiment E6's JAX code follows this approach.</td>
    </tr>
    <tr>
      <td><code>#130</code></td>
      <td><strong><a href="https://arxiv.org/abs/2205.14135" target="_blank" rel="noopener">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</a></strong></td>
      <td>Tri Dao, Daniel Y. Fu et al. (Stanford, NeurIPS)</td>
      <td>A milestone in architecture-aware computation: Online Softmax performs tiled incremental normalization, completing tiled matrix multiplication and dynamic accumulation in fast on-chip SRAM. It never materializes the huge T x T attention matrix, reducing VRAM by an order of magnitude and increasing speed severalfold.</td>
      <td>A beautiful move in algorithm optimization: Online Softmax uses scalar recurrence with the global maximum and exponential normalization factor, giving results exactly equivalent to the full computation.</td>
    </tr>
    <tr>
      <td><code>#131</code></td>
      <td><strong><a href="https://arxiv.org/abs/2307.08691" target="_blank" rel="noopener">FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning</a></strong></td>
      <td>Tri Dao (Princeton, ICLR)</td>
      <td>Redesigns the division of work among threads: it moves the outer loop parallelized along sequence length into the inner loop, optimizes Warp-level data communication, and removes unnecessary shared-memory reads and writes, raising compute utilization from 35% to 73% of the theoretical peak.</td>
      <td>See how GPU ThreadBlocks and Warps are scheduled, and how register throughput is squeezed out of instruction pipelines.</td>
    </tr>
    <tr>
      <td><code>#132</code></td>
      <td><strong><a href="https://arxiv.org/abs/2407.08608" target="_blank" rel="noopener">FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision on Hopper</a></strong></td>
      <td>Jay Shah et al. (Colfax / Meta / Princeton)</td>
      <td>Fully unlocks NVIDIA Hopper features: it combines TMA asynchronous direct memory access, interleaved decoupling of Tensor Core and TMA Warp roles (the Producer-Consumer model), and FP8 dynamic block quantization to approach physical hardware speed limits.</td>
      <td>The current heights of single-GPU operator optimization. This is the clearest view of how critical microarchitecture-level tuning is to the entire infrastructure.</td>
    </tr>
    <tr>
      <td><code>#133</code></td>
      <td><strong><a href="https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf" target="_blank" rel="noopener">Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations</a></strong></td>
      <td>Philippe Tillet et al. (OpenAI / Harvard)</td>
      <td>Introduces a Block-level intermediate representation and an autotuning compiler: researchers write custom high-performance GPU operators in Python-like syntax, while the compiler automatically handles memory coalescing, shared-memory double buffering, and instruction-pipeline scheduling.</td>
      <td>OpenAI's open-source high-performance GPU programming language: write kernels close to hand-written CUDA using syntax close to pure Python.</td>
    </tr>
    <tr>
      <td><code>#134</code></td>
      <td><strong><a href="https://arxiv.org/abs/2309.06180" target="_blank" rel="noopener">Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)</a></strong></td>
      <td>Woosuk Kwon et al. (UC Berkeley, SOSP)</td>
      <td>Introduces PagedAttention, inspired by operating-system virtual-memory paging: it divides the dynamically variable-length KV Cache into discrete blocks (Block-table) for noncontiguous physical VRAM management, virtually eliminating internal VRAM fragmentation and increasing concurrent inference throughput 2-4 times.</td>
      <td>An example of operating-system paging algorithms brought into deep-learning systems. Module 08 and the second part of experiment E8 evaluate it.</td>
    </tr>
    <tr>
      <td><code>#135</code></td>
      <td><strong><a href="https://github.com/NVIDIA/TensorRT-LLM" target="_blank" rel="noopener">TensorRT-LLM: A High-Performance Library for LLM Inference</a></strong></td>
      <td>NVIDIA Systems Architecture Group</td>
      <td>Combines Continuous / In-Flight Batching, KV cache quantization (FP8/INT8), deep fusion of tensor-parallel operators, and microarchitecture optimization into a production-grade inference pipeline for deployment across multiple GPUs on one machine.</td>
      <td>A reference implementation for production LLM deployment: it is all you need to see how dynamically arriving requests are queued and scheduled.</td>
    </tr>
    <tr>
      <td><code>#136</code></td>
      <td><strong><a href="https://link.springer.com/article/10.1007/s10766-005-3580-3" target="_blank" rel="noopener">Optimization of Collective Communication Operations in MPICH</a></strong></td>
      <td>Rajeev Thakur, Rolf Rabenseifner, William Gropp (Argonne / UIUC, IJHPCA)</td>
      <td>A classic mathematical reference on collective communication: it derives transmission latency and bandwidth costs for Ring-AllReduce, Recursive Doubling, and two-phase algorithms, proving that ring-topology communication volume remains constant and independent of node count N for long messages.</td>
      <td>A model derivation for communication algorithms: you should be able to derive the ring AllReduce transfer volume 2*(N-1)/N * S yourself.</td>
    </tr>
    <tr>
      <td><code>#137</code></td>
      <td><strong><a href="https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html" target="_blank" rel="noopener">NCCL (NVIDIA Collective Communications Library) Developer Architecture Guide</a></strong></td>
      <td>NVIDIA</td>
      <td>Reveals details of collective-communication topology construction across NVLink and InfiniBand in GPU clusters: it automatically detects intranode topology, builds Dual Rings and Trees, and uses GPU Kernels to drive DMA directly for low-latency, high-bandwidth data aggregation.</td>
      <td>A diagnostic manual when multi-GPU training hangs on communication (NCCL Timeout). It also explains why PCIe topology and NUMA binding matter.</td>
    </tr>
    <tr>
      <td><code>#138</code></td>
      <td><strong><a href="https://arxiv.org/abs/2202.07848" target="_blank" rel="noopener">SpotCheck & Singularity: Scheduling and Fault Tolerance for Hyperscale AI Training</a></strong></td>
      <td>Jayashree Mohan et al. (Microsoft Research / CMU, EuroSys)</td>
      <td>Breaks down fault diagnosis and elastic scheduling for hyperscale GPU clusters: for Silent Data Corruption (SDC), single-GPU disconnections, and checkpoint-recovery overhead, it proposes second-scale global snapshots and transparent migration.</td>
      <td>A thousand-GPU cluster suffers a hardware failure every few dozen hours on average. Without good fault tolerance, even the best model cannot reach production.</td>
    </tr>
    <tr>
      <td><code>#139</code></td>
      <td><strong><a href="https://engineering.fb.com/2024/08/05/data-center-engineering/meta-artificial-intelligence-cluster-network-architecture/" target="_blank" rel="noopener">Rail-Optimized Network Topologies for Large-Scale AI Clusters</a></strong></td>
      <td>Anurag Mudigonda et al. (Meta Platforms)</td>
      <td>A deep breakdown of Meta's 24,000-GPU cluster network topology: a Rail-Optimized fat-tree architecture strictly confines tensor-parallel and pipeline-parallel collective communication to switches on the same rail, eliminating congestion and cross-rail jitter.</td>
      <td>Graph theory and network topology applied in data centers: the wiring determines how parallel algorithms must be written.</td>
    </tr>
    <tr>
      <td><code>#140</code></td>
      <td><strong><a href="https://arxiv.org/abs/2211.17192" target="_blank" rel="noopener">Fast Inference from Transformers via Speculative Decoding</a></strong></td>
      <td>Yaniv Leviathan, Matan Kalman, Yossi Matias (Google Research, ICML)</td>
      <td>Introduces Speculative Decoding: a small, fast Draft Model generates K candidate tokens, then the target large model verifies them through rejection sampling in a single parallel forward pass. Rigorous mathematics guarantees an unchanged output probability distribution and a 2-3 times speedup.</td>
      <td>A small model drafts Tokens and a large model verifies them in one parallel batch step. Inference becomes 2-3 times faster while the output distribution stays unchanged.</td>
    </tr>
    <tr>
      <td><code>#141</code></td>
      <td><strong><a href="https://arxiv.org/abs/2302.01318" target="_blank" rel="noopener">Accelerating Large Language Model Decoding with Speculative Sampling</a></strong></td>
      <td>Charlie Chen et al. (DeepMind)</td>
      <td>Independently introduces Speculative Sampling, proving the Markov-chain acceptance probability distribution of rejection sampling and showing that acceptance rate depends on the Total Variation Distance between draft and target models.</td>
      <td>TV distance controls the similarity of two discrete distributions here, giving the theoretical upper bound on the inference speedup ratio.</td>
    </tr>
    <tr>
      <td><code>#142</code></td>
      <td><strong><a href="https://arxiv.org/abs/2401.18079" target="_blank" rel="noopener">KVquant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization</a></strong></td>
      <td>Coleman Hooper et al. (UC Berkeley, NeurIPS)</td>
      <td>Pushes KV Cache quantization to the limit: nonuniform quantile normalization, per-channel outlier isolation, and 3-bit / 4-bit sparse encoding enable lossless loading of ultralong contexts with tens of millions of tokens into a single server's memory.</td>
      <td>A very effective method when historical states of long audio must stay resident in VRAM: combine numerical statistics with hardware memory access.</td>
    </tr>
    <tr>
      <td><code>#143</code></td>
      <td><strong><a href="https://fizzbee.io/" target="_blank" rel="noopener">FizzBee: Formally Specifying and Model Checking Distributed Systems</a></strong></td>
      <td>Keisuke Kamahori et al. (CMU)</td>
      <td>A formal specification and model-checking tool for distributed consensus, communication state machines, and concurrent pipelines. It exhaustively checks state-transition graphs for Deadlock and Race Conditions.</td>
      <td>Use mathematical logic to verify the correctness of complex concurrent systems. This is what formal methods look like in engineering.</td>
    </tr>
    <tr>
      <td><code>#144</code></td>
      <td><strong><a href="https://arxiv.org/abs/2303.06865" target="_blank" rel="noopener">FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU</a></strong></td>
      <td>Ying Sheng et al. (Stanford, ICML)</td>
      <td>Models the three-tier storage hierarchy of VRAM, RAM, and SSD as a Linear Integer Programming problem, deriving a globally throughput-optimal tensor-block storage and prefetch schedule that runs a 175B model on a single 16GB GPU.</td>
      <td>The old operations-research problem of resource-constrained scheduling applied to edge hardware: even a single 16GB GPU can run a 175B model.</td>
    </tr>
    <tr>
      <td><code>#145</code></td>
      <td><strong><a href="https://arxiv.org/abs/2305.14314" target="_blank" rel="noopener">QLoRA: Efficient Finetuning of Quantized LLMs</a></strong></td>
      <td>Tim Dettmers et al. (Washington, NeurIPS)</td>
      <td>Introduces QLoRA: it derives the information-optimal quantization type NormalFloat4 (NF4) from normal-distribution theory, uses Double Quantization to compress constant scaling overhead, and dequantizes during backpropagation, allowing a single 24GB consumer GPU to fine-tune a 65B model.</td>
      <td>The theoretical foundation for module 07 and experiment E4. You should be able to work through how NF4 truncates a Gaussian distribution at equal quantiles yourself.</td>
    </tr>
    <tr>
      <td><code>#146</code></td>
      <td><strong><a href="https://web.stanford.edu/class/cs224n/" target="_blank" rel="noopener">CS224N: Natural Language Processing with Deep Learning</a></strong></td>
      <td>Christopher D. Manning et al. (Stanford University)</td>
      <td>The world's leading open course on NLP and language modeling: from Word2Vec embedding calculus, matrix differentiation for backpropagation, and RNNs to a panorama of modern Transformer architectures and alignment.</td>
      <td>The easiest video course for systematically learning word-embedding geometry, gradient derivation, and soft attention. Assignments require hand-derived differentiation, making it well suited to Cambridge STEP preparation.</td>
    </tr>
    <tr>
      <td><code>#147</code></td>
      <td><strong><a href="https://stanford-cs336.github.io/spring2024/" target="_blank" rel="noopener">CS336: Language Modeling from Scratch</a></strong></td>
      <td>Pratyush Patel, Arun Dunna et al. (Stanford University)</td>
      <td>A demanding Stanford course: students must implement a BPE tokenizer, Transformer operators, FlashAttention, and a Megatron-LM parallel system from scratch, then complete training on a cluster.</td>
      <td>The course closest to this course's content structure: assignment standards and code rigor for each module and experiments E1-E8 are set against CS336's requirements.</td>
    </tr>
    <tr>
      <td><code>#148</code></td>
      <td><strong><a href="http://phontron.com/class/anlp2024/" target="_blank" rel="noopener">CS 11-711: Advanced Natural Language Processing</a></strong></td>
      <td>Graham Neubig et al. (Carnegie Mellon University)</td>
      <td>An advanced open course from CMU's Language Technologies Institute (LTI): it goes deep into frontier model scaling, retrieval-augmented generation (RAG), Agent reasoning mechanisms, and automated evaluation methodology.</td>
      <td>Corresponds to modules 17-19. After building your foundations, use this course to follow frontier seminar topics.</td>
    </tr>
    <tr>
      <td><code>#149</code></td>
      <td><strong><a href="http://rail.eecs.berkeley.edu/deeprlcourse/" target="_blank" rel="noopener">CS285: Deep Reinforcement Learning</a></strong></td>
      <td>Sergey Levine et al. (UC Berkeley)</td>
      <td>Widely regarded as the leading open course in reinforcement learning: it covers the policy gradient theorem, value-function approximation, Actor-Critic, natural policy gradients (TRPO), and model-based reinforcement learning (MBRL).</td>
      <td>Start here to derive the measure transformations and Markov decision process (MDP) dynamics behind PPO, DPO, and GRPO clearly.</td>
    </tr>
    <tr>
      <td><code>#150</code></td>
      <td><strong><a href="http://introtodeeplearning.com/" target="_blank" rel="noopener">6.S191: Introduction to Deep Learning</a></strong></td>
      <td>Alexander Amini & Ava Soleimany (MIT)</td>
      <td>MIT's official introduction to deep learning: it balances high-quality animation with formula derivations, thoroughly covering convolutional, recurrent, and attention models, plus frontiers in audio and generative modeling.</td>
      <td>An efficient way to build an overall framework. Pay particular attention to the lectures on temporal generation of audio waveforms and acoustic features.</td>
    </tr>
    <tr>
      <td><code>#151</code></td>
      <td><strong><a href="https://karpathy.ai/zero-to-hero.html" target="_blank" rel="noopener">Neural Networks: Zero to Hero (nanoGPT & micrograd)</a></strong></td>
      <td>Andrej Karpathy (Eureka Labs / OpenAI)</td>
      <td>Widely recognized as the best from-scratch implementation series: build the scalar automatic differentiation engine micrograd, bigram models, MLPs, the BPE tokenizer minbpe, and finally a fully working nanoGPT.</td>
      <td>Corresponds to experiments E1-E3. Every line of code is written out without third-party wrappers. It is the best place to start building confidence at the code level.</td>
    </tr>
    <tr>
      <td><code>#152</code></td>
      <td><strong><a href="https://course.fast.ai/" target="_blank" rel="noopener">Practical Deep Learning for Coders</a></strong></td>
      <td>Jeremy Howard et al. (Fast.ai)</td>
      <td>An excellent top-down practical engineering course: it advocates getting a minimal reproducible model running quickly and emphasizes the practical impact of the LR Finder, weight decay, and data cleaning.</td>
      <td>Very useful for building engineering-tuning intuition, and for developing the habit of "write 20 lines of minimal code to test the hypothesis first."</td>
    </tr>
    <tr>
      <td><code>#153</code></td>
      <td><strong><a href="https://www.oreilly.com/library/view/designing-machine-learning/9781098107956/" target="_blank" rel="noopener">Designing Machine Learning Systems</a></strong></td>
      <td>Chip Huyen (Stanford / Claypot AI, O'Reilly)</td>
      <td>A systematic analysis of enterprise-grade end-to-end ML systems engineering: Data Drift in data pipelines, feature stores, streaming computation systems, monitoring, and continuous deployment.</td>
      <td>An architecture guide for model serving: it covers how dynamic batching, continuous batching, and persistent-connection microservices reduce latency.</td>
    </tr>
    <tr>
      <td><code>#154</code></td>
      <td><strong><a href="https://www.aisafetybook.com/" target="_blank" rel="noopener">Introduction to AI Safety, Ethics, and Society</a></strong></td>
      <td>Dan Hendrycks et al. (Center for AI Safety / UC Berkeley)</td>
      <td>A systematic account of the frontiers of AI safety: adversarial attacks, Reward Hacking, interpretability inside models, emergent deception, and compliance guidelines for model weights.</td>
      <td>Corresponds to module 20 and appendix D. This book gives reliable academic explanations for technology-ethics and system-safety questions often asked in interviews.</td>
    </tr>
    <tr>
      <td><code>#155</code></td>
      <td><strong><a href="https://openai.com/research/" target="_blank" rel="noopener">OpenAI Research Publications Compendium</a></strong></td>
      <td>OpenAI Research Team</td>
      <td>An archive collecting technical reports and research papers from GPT-1/2/3/4, InstructGPT, DALL-E, and Whisper to o1/o3.</td>
      <td>For firsthand material on each paradigm shift, come here to browse System Cards and engineering-appendix data.</td>
    </tr>
    <tr>
      <td><code>#156</code></td>
      <td><strong><a href="https://deepmind.google/research/publications/" target="_blank" rel="noopener">Google DeepMind Research Publications</a></strong></td>
      <td>Google DeepMind</td>
      <td>Covers reports on cutting-edge scientific discoveries and general intelligence, including AlphaGo, AlphaFold, WaveNet, Chinchilla Scaling Laws, and the Gemini model series.</td>
      <td>WaveNet and modern neural audio-synthesis models came from here. You can also see how they bring mathematical physics structures into deep learning.</td>
    </tr>
    <tr>
      <td><code>#157</code></td>
      <td><strong><a href="https://www.anthropic.com/research" target="_blank" rel="noopener">Anthropic Core Research Papers & Interpretability</a></strong></td>
      <td>Anthropic Research</td>
      <td>Frontier safety and mechanistic research centered on Constitutional AI, Scaling Laws, and monosemantic-neuron interpretability (Monosemanticity / Dictionary Learning).</td>
      <td>A frontier direction that uses high-dimensional sparse autoencoders (SAE) to unpack internal Transformer activations. It is very thought-provoking for people doing applied mathematics.</td>
    </tr>
    <tr>
      <td><code>#158</code></td>
      <td><strong><a href="https://ai.meta.com/research/" target="_blank" rel="noopener">Meta Fundamental AI Research (FAIR) Open Science</a></strong></td>
      <td>Meta FAIR</td>
      <td>The main provider of foundations for the open-source ecosystem: full-stack open-source research white papers for the PyTorch core framework, the LLaMA series, AudioCraft, Segment Anything, and more.</td>
      <td>Technical documentation and pretrained weights are all open. It is well worth exploring for individual developers building projects or preparing application materials.</td>
    </tr>
    <tr>
      <td><code>#159</code></td>
      <td><strong><a href="https://huggingface.co/docs" target="_blank" rel="noopener">Hugging Face Open-Source AI Ecosystem Documentation</a></strong></td>
      <td>Hugging Face Team</td>
      <td>The de facto unified-interface standard shared by industry and academia: modular documentation for Transformers, TRL, PEFT, Datasets, Accelerate, and Tokenizers.</td>
      <td>The code foundation for hands-on experiments throughout the course. Follow it when migrating from single-GPU prototypes to multi-GPU distributed environments too.</td>
    </tr>
    <tr>
      <td><code>#160</code></td>
      <td><strong><a href="https://docs.jaxstack.ai/en/latest/" target="_blank" rel="noopener">JAX AI Stack Documentation & Tutorials</a></strong></td>
      <td>JAX Core Team (Google)</td>
      <td>Pure functional automatic differentiation plus the XLA compiler: JAX, Flax NNX, Optax, Orbax, and Grain form a stack for scientific computing and highly concurrent large models.</td>
      <td>The main setting for experiment E6. Composable function transformations (jit, grad, vmap, pmap) fit naturally with mathematical thinking, so people with a mathematics background should find it easy to pick up.</td>
    </tr>
  </tbody>
</table>

<h3>2. Four engineering information sources, four practical questions</h3>
<div class="grid2">
  <div class="card">
    <h5>TRL documentation - The operating manual</h5>
    <p><strong>Answers "how do I do it?"</strong> When you need SFT / DPO / GRPO / distillation, this is the only authority:
      every Trainer parameter, what the dataset should look like, how to save VRAM, and how to use multiple GPUs.</p>
    <p><strong>How to use it</strong>: Run a minimal example from Quickstart ? jump straight to the relevant Trainer page ? read How-to when problems arise.
      <em>Do not</em> read it from beginning to end. It is not a textbook.</p>
  </div>
  <div class="card">
    <h5>Hugging Face Learn - The systematic textbook</h5>
    <p><strong>Answers "what is this, and why?"</strong> LLM Course and Agents Course have complete chapter structures,
      runnable notebooks, and quizzes, making them useful for filling conceptual gaps.</p>
    <p><strong>How to use it</strong>: Read by chapter, but only to fill gaps. Skip chapters you already understand,
      and save your time for directly practical parts such as chapters 5, 6, and 11.</p>
  </div>
  <div class="card">
    <h5>JAX AI Stack - A comparison with a second ecosystem</h5>
    <p><strong>Answers "how would I write the same thing with different tools?"</strong> Its miniGPT tutorial is the official example of NNX + Optax + Grain,
      and explicitly covers <span class="t" data-tterm="SPMD" data-d="Single Program Multiple Data: the same program processes different data shards on different devices. JAX uses Mesh and PartitionSpec to let the compiler handle sharding automatically.">SPMD</span>
      parallelism and mesh configuration.</p>
    <p><strong>How to use it</strong>: Read it after completing the PyTorch miniGPT (experiment E3), filling in the comparison table in appendix B as you go.</p>
  </div>
  <div class="card">
    <h5>Google Colab - Get the code running</h5>
    <p><strong>Answers "does it actually run?"</strong> Any documentation may differ from your reality in version, VRAM, or drivers.
      Only actual Colab output counts.</p>
    <p><strong>How to use it</strong>: Run an environment check before each experiment (<code>!nvidia-smi</code>,
      <code>jax.devices()</code>, <code>pip show trl</code>), and write the conclusions in your experiment log.</p>
  </div>
</div>

<h4>When you hit a problem, check in this order</h4>
<div class="flow">
  <div class="nd hi">Error message</div><div class="ar">?</div>
  <div class="nd">Library Quickstart / Troubleshoot</div><div class="ar">?</div>
  <div class="nd">Relevant Trainer / API page</div><div class="ar">?</div>
  <div class="nd">How-to guide</div><div class="ar">?</div>
  <div class="nd">Write your own 20-line minimal reproduction</div><div class="ar">?</div>
  <div class="nd">Only then search videos or forums</div>
</div>
<p>
  Notice where the last step sits: <strong>videos and forums are the last resort, not the first</strong>.
  The reason is simple: documentation is versioned, searchable, and citable. Video is one-dimensional and unsearchable,
  and its freshness is hidden in the publication date.
</p>

<h3>3. Table 1 - The Hugging Face ecosystem map</h3>
<table class="tbl small">
  <thead><tr><th>Library / Product</th><th>What it is</th><th>When to use it</th><th>Where to read</th></tr></thead>
  <tbody>
    <tr>
      <td><code>transformers</code></td>
      <td>A unified interface for models and tokenizers, the foundation of everything</td>
      <td>Loading any pretrained model, writing forward passes, running inference</td>
      <td><a href="https://huggingface.co/docs/transformers/index" target="_blank" rel="noopener">docs/transformers</a></td>
    </tr>
    <tr>
      <td><code>datasets</code></td>
      <td>An Arrow-backed dataset library with memory mapping and streaming</td>
      <td>Loading Hub data, preprocessing with <code>map</code>, splitting data</td>
      <td><a href="https://huggingface.co/docs/datasets/index" target="_blank" rel="noopener">docs/datasets</a></td>
    </tr>
    <tr>
      <td><code>tokenizers</code></td>
      <td>Rust-implemented tokenizers: BPE / WordPiece / Unigram</td>
      <td>Training your own vocabulary, studying tokenization behavior (experiment E2)</td>
      <td><a href="https://huggingface.co/docs/tokenizers/index" target="_blank" rel="noopener">docs/tokenizers</a></td>
    </tr>
    <tr>
      <td><code>accelerate</code></td>
      <td>An abstraction layer turning a "single-GPU script" into "multi-GPU / mixed precision"</td>
      <td>Running the same training script on different hardware</td>
      <td><a href="https://huggingface.co/docs/accelerate/index" target="_blank" rel="noopener">docs/accelerate</a></td>
    </tr>
    <tr>
      <td><code>peft</code></td>
      <td>Parameter-efficient fine-tuning: LoRA / DoRA / IA3 / prompt tuning</td>
      <td>Not enough VRAM for full fine-tuning, or a need to save small adapters (E4)</td>
      <td><a href="https://huggingface.co/docs/peft/index" target="_blank" rel="noopener">docs/peft</a></td>
    </tr>
    <tr>
      <td><code>trl</code></td>
      <td>The full post-training suite: SFT / DPO / GRPO / KTO / RLOO / reward models / distillation</td>
      <td>Alignment training, from supervised fine-tuning to preference optimization (E4, E5)</td>
      <td><a href="https://huggingface.co/docs/trl/index" target="_blank" rel="noopener">docs/trl</a></td>
    </tr>
    <tr>
      <td><code>evaluate</code></td>
      <td>A unified metrics interface (accuracy, BLEU, perplexity, and more)</td>
      <td>Matching metric definitions to papers or other people's results</td>
      <td><a href="https://huggingface.co/docs/evaluate/index" target="_blank" rel="noopener">docs/evaluate</a></td>
    </tr>
    <tr>
      <td><code>bitsandbytes</code></td>
      <td>k-bit quantization: 8-bit optimizers, LLM.int8(), NF4 (QLoRA)</td>
      <td>4-bit loading for inference, QLoRA fine-tuning (E8)</td>
      <td><a href="https://huggingface.co/docs/bitsandbytes/index" target="_blank" rel="noopener">docs/bitsandbytes</a></td>
    </tr>
    <tr>
      <td><code>safetensors</code></td>
      <td>A safe tensor serialization format replacing pickle</td>
      <td>Publishing weights, avoiding arbitrary code execution during deserialization</td>
      <td><a href="https://huggingface.co/docs/safetensors/index" target="_blank" rel="noopener">docs/safetensors</a></td>
    </tr>
    <tr>
      <td><code>vLLM</code></td>
      <td>A high-throughput inference engine, PagedAttention + continuous batching</td>
      <td>Hosting your own service, measuring throughput and latency (E8)</td>
      <td><a href="https://docs.vllm.ai/en/latest/" target="_blank" rel="noopener">docs.vllm.ai</a></td>
    </tr>
    <tr>
      <td>Hub (models / datasets)</td>
      <td>Hosting weights and data, version management, model cards</td>
      <td>Finding base models and datasets, publishing your adapter</td>
      <td><a href="https://huggingface.co/docs/hub/index" target="_blank" rel="noopener">docs/hub</a></td>
    </tr>
    <tr>
      <td>Jobs</td>
      <td>Running training scripts on Hugging Face-hosted compute</td>
      <td>Running one-off training jobs when local hardware and Colab are insufficient</td>
      <td><a href="https://huggingface.co/docs/hub/jobs" target="_blank" rel="noopener">docs/hub/jobs</a></td>
    </tr>
    <tr>
      <td>Spaces</td>
      <td>Hosted demo applications (Gradio / Streamlit / Docker)</td>
      <td>Turning a quantized model into an interactive demo for application materials</td>
      <td><a href="https://huggingface.co/docs/hub/spaces" target="_blank" rel="noopener">docs/hub/spaces</a></td>
    </tr>
    <tr>
      <td><code>tiktoken</code></td>
      <td>OpenAI's BPE tokenizer (r50k / cl100k / o200k)</td>
      <td>Tokenization comparison experiments, data preparation for the JAX tutorial (E2, E6)</td>
      <td><a href="https://github.com/openai/tiktoken" target="_blank" rel="noopener">github/tiktoken</a></td>
    </tr>
  </tbody>
</table>

<h3>4. A page-by-page checklist of TRL documentation</h3>
<p>
  This section is probably the part most worth saving. TRL versions move quickly, and the API is tightly tied to the documentation,
  so "which page to read" matters much more than "how much to read." All links point to pages under the prefix
  <code>https://huggingface.co/docs/trl/</code>.
</p>

<h4>4.1 Getting started (get it running first)</h4>
<table class="tbl small">
  <thead><tr><th>Page</th><th>Link</th><th>When to read it</th></tr></thead>
  <tbody>
    <tr><td>TRL overview</td><td><a href="https://huggingface.co/docs/trl/index" target="_blank" rel="noopener">/docs/trl/index</a></td><td>First look at the left-hand contents to get an overview of which Trainers exist</td></tr>
    <tr><td>Installation</td><td><a href="https://huggingface.co/docs/trl/installation" target="_blank" rel="noopener">/docs/trl/installation</a></td><td>On first installation or version conflicts. Watch its related requirements for transformers / peft versions</td></tr>
    <tr><td>Quickstart</td><td><a href="https://huggingface.co/docs/trl/quickstart" target="_blank" rel="noopener">/docs/trl/quickstart</a></td><td><strong>The first stop</strong>. Get a minimal SFT example running before reading further</td></tr>
  </tbody>
</table>

<h4>4.2 Conceptual Guides (build a mental model)</h4>
<table class="tbl small">
  <thead><tr><th>Page</th><th>Link</th><th>When to read it</th></tr></thead>
  <tbody>
    <tr><td>Chat Templates</td><td><a href="https://huggingface.co/docs/trl/chat_templates" target="_blank" rel="noopener">/docs/trl/chat_templates</a></td><td>When your model's output format is strange or your data uses conversation format. This is the most common source of confusion</td></tr>
    <tr><td>Dataset Formats</td><td><a href="https://huggingface.co/docs/trl/dataset_formats" target="_blank" rel="noopener">/docs/trl/dataset_formats</a></td><td><strong>Required reading</strong> before preparing data. SFT / DPO / GRPO require completely different field names</td></tr>
    <tr><td>Paper Index</td><td><a href="https://huggingface.co/docs/trl/paper_index" target="_blank" rel="noopener">/docs/trl/paper_index</a></td><td>When you want the original papers. It lists the sources of DPO / GRPO / KTO / RLOO by method</td></tr>
  </tbody>
</table>

<h4>4.3 Trainers (look up as needed, do not read through)</h4>
<table class="tbl small">
  <thead><tr><th>Page</th><th>Link</th><th>When to read it</th></tr></thead>
  <tbody>
    <tr><td>SFT Trainer</td><td><a href="https://huggingface.co/docs/trl/sft_trainer" target="_blank" rel="noopener">/docs/trl/sft_trainer</a></td><td>Experiment E4. Focus on data formats, <code>completion_only_loss</code>, and packing-related parameters</td></tr>
    <tr><td>DPO Trainer</td><td><a href="https://huggingface.co/docs/trl/dpo_trainer" target="_blank" rel="noopener">/docs/trl/dpo_trainer</a></td><td>Experiment E5. Focus on <code>beta</code>, how to supply the reference model, and log fields for implicit rewards</td></tr>
    <tr><td>GRPO Trainer</td><td><a href="https://huggingface.co/docs/trl/grpo_trainer" target="_blank" rel="noopener">/docs/trl/grpo_trainer</a></td><td>For reinforcement learning with verifiable rewards (mathematics / code). It is currently the most common online RL method</td></tr>
    <tr><td>KTO Trainer</td><td><a href="https://huggingface.co/docs/trl/kto_trainer" target="_blank" rel="noopener">/docs/trl/kto_trainer</a></td><td>When you only have "good / bad" binary labels and cannot form preference pairs</td></tr>
    <tr><td>Reward Trainer</td><td><a href="https://huggingface.co/docs/trl/reward_trainer" target="_blank" rel="noopener">/docs/trl/reward_trainer</a></td><td>For classic RLHF: train a reward model first, then optimize the policy</td></tr>
    <tr><td>RLOO Trainer</td><td><a href="https://huggingface.co/docs/trl/rloo_trainer" target="_blank" rel="noopener">/docs/trl/rloo_trainer</a></td><td>When you want a lighter online RL baseline than PPO (REINFORCE leave-one-out)</td></tr>
    <tr><td>Distillation Trainer</td><td><a href="https://huggingface.co/docs/trl/distillation_trainer" target="_blank" rel="noopener">/docs/trl/distillation_trainer</a></td><td>When distilling a large model's abilities into a small model</td></tr>
  </tbody>
</table>

<h4>4.4 How-to Guides (for specific engineering problems)</h4>
<table class="tbl small">
  <thead><tr><th>Page</th><th>Link</th><th>Problem it solves</th></tr></thead>
  <tbody>
    <tr><td>CLI</td><td><a href="https://huggingface.co/docs/trl/clis" target="_blank" rel="noopener">/docs/trl/clis</a></td><td>Launch training straight from the command line when you do not want to write Python</td></tr>
    <tr><td>Training using Jobs</td><td><a href="https://huggingface.co/docs/trl/jobs_training" target="_blank" rel="noopener">/docs/trl/jobs_training</a></td><td>Submit training to run on HF Jobs</td></tr>
    <tr><td>Customizing the Training</td><td><a href="https://huggingface.co/docs/trl/customization" target="_blank" rel="noopener">/docs/trl/customization</a></td><td>Customize losses or callbacks, or rewrite the training loop</td></tr>
    <tr><td>Reducing Memory Usage</td><td><a href="https://huggingface.co/docs/trl/reducing_memory_usage" target="_blank" rel="noopener">/docs/trl/reducing_memory_usage</a></td><td><strong>The first stop for OOM</strong>: gradient checkpointing, 4-bit, Liger, sequence packing</td></tr>
    <tr><td>Speeding Up Training</td><td><a href="https://huggingface.co/docs/trl/speeding_up_training" target="_blank" rel="noopener">/docs/trl/speeding_up_training</a></td><td>It runs but is too slow: FlashAttention, sequence packing, batch size</td></tr>
    <tr><td>Distributing Training</td><td><a href="https://huggingface.co/docs/trl/distributing_training" target="_blank" rel="noopener">/docs/trl/distributing_training</a></td><td>Move to multiple GPUs / multiple machines</td></tr>
    <tr><td>Training Beyond 1M Tokens</td><td><a href="https://huggingface.co/docs/trl/long_context_training" target="_blank" rel="noopener">/docs/trl/long_context_training</a></td><td>Extend context to very long lengths (long documents, long conversations)</td></tr>
    <tr><td>Using Trained Models</td><td><a href="https://huggingface.co/docs/trl/use_model" target="_blank" rel="noopener">/docs/trl/use_model</a></td><td><strong>Required reading after training</strong>: correctly load the model you produced</td></tr>
  </tbody>
</table>

<h4>4.5 Integrations (interfaces with other libraries)</h4>
<table class="tbl small">
  <thead><tr><th>Integration</th><th>Link</th><th>Why it is worth reading</th></tr></thead>
  <tbody>
    <tr><td>PEFT</td><td><a href="https://huggingface.co/docs/trl/peft_integration" target="_blank" rel="noopener">/docs/trl/peft_integration</a></td><td>All the details for experiments E4 / E5: LoRA configuration, saving on the reference model, merging adapters</td></tr>
    <tr><td>vLLM</td><td><a href="https://huggingface.co/docs/trl/vllm_integration" target="_blank" rel="noopener">/docs/trl/vllm_integration</a></td><td>Use vLLM to speed up generative training (the key optimization for GRPO's sampling stage)</td></tr>
    <tr><td>Unsloth</td><td><a href="https://huggingface.co/docs/trl/unsloth_integration" target="_blank" rel="noopener">/docs/trl/unsloth_integration</a></td><td>Improve both fine-tuning speed and VRAM usage on a single GPU</td></tr>
    <tr><td>Liger Kernel</td><td><a href="https://huggingface.co/docs/trl/liger_kernel_integration" target="_blank" rel="noopener">/docs/trl/liger_kernel_integration</a></td><td>Reduce VRAM use through fused operators, enabled with one line</td></tr>
    <tr><td>DeepSpeed</td><td><a href="https://huggingface.co/docs/trl/deepspeed_integration" target="_blank" rel="noopener">/docs/trl/deepspeed_integration</a></td><td>ZeRO sharding: share VRAM costs across GPUs in training</td></tr>
  </tbody>
</table>

<section class="blk blk-warn">
  <h4><span class="ic">!</span>A tested detail about link formats</h4>
  <p>
    The official URLs for the five Integrations pages <strong>include the <code>_integration</code> suffix</strong>
    (such as <code>/docs/trl/peft_integration</code>). Short forms (such as <code>/docs/trl/peft</code>) currently exist only in
    the <code>main</code> version. Pointing to a stable version shows "this page does not exist in this version."
    If you copied a short link from an old tutorial and got a 404, simply add <code>_integration</code>.
  </p>
  <p>
    Likewise, TRL's <code>how-to</code> pages have changed names since early versions. When you find a dead link,
    <strong>always enter through the left-hand contents on <a href="https://huggingface.co/docs/trl/index" target="_blank" rel="noopener">/docs/trl/index</a>
    </strong>, rather than trusting any secondhand link.
  </p>
</section>

<h3>5. Table 2 - Learning paths and experiment mapping</h3>
<p>
  The table below is organized by "which sections to read first" rather than "which resource to read." Time and energy are always limited: the panoramic reading list connects the academic landscape, while hands-on work should target experiment outputs.
</p>
<table class="tbl small">
  <thead><tr><th>Resource</th><th>Link</th><th>Sections to read first</th><th>Matching experiment</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Hugging Face Learn</strong> (main entry point)</td>
      <td><a href="https://huggingface.co/learn" target="_blank" rel="noopener">huggingface.co/learn</a></td>
      <td>First check the course list and available language versions here, then decide whether to commit to a course</td>
      <td>—</td>
    </tr>
    <tr>
      <td><strong>LLM Course</strong></td>
      <td><a href="https://huggingface.co/learn/llm-course/chapter1/1" target="_blank" rel="noopener">learn/llm-course</a></td>
      <td>Chapter 1, sections 1?6 (Transformer and LLM foundations) ? chapter 6 (the Tokenizers library) ? chapter 5 (the Datasets library)
        ? chapter 11 (fine-tuning large models) ? chapter 12 (reasoning models). Consult chapters 7?10 as needed</td>
      <td>E1, E2, E4</td>
    </tr>
    <tr>
      <td><strong>Agents Course</strong></td>
      <td><a href="https://huggingface.co/learn/agents-course/unit0/introduction" target="_blank" rel="noopener">learn/agents-course</a></td>
      <td>Unit 1 (Agent Fundamentals: tools, message formats, special tokens, chat templates) ? Unit 2.1 (smolagents)
        ? Bonus Unit 1 (fine-tuning models for function calling). Read Units 3 and 4 only if you are doing an agent project</td>
      <td>E4 (practical background for chat templates)</td>
    </tr>
    <tr>
      <td><strong>JAX AI Stack</strong> (main entry point)</td>
      <td><a href="https://docs.jaxstack.ai/en/latest/" target="_blank" rel="noopener">docs.jaxstack.ai</a></td>
      <td>First read the Tutorials list and "Which libraries make up JAX AI Stack" (JAX / Flax / Orbax / Optax / Grain / ml_dtypes)</td>
      <td>E6</td>
    </tr>
    <tr>
      <td><strong>"Train a miniGPT language model with JAX"</strong></td>
      <td><a href="https://docs.jaxstack.ai/en/latest/JAX_for_LLM_pretraining.html" target="_blank" rel="noopener">JAX_for_LLM_pretraining.html</a></td>
      <td>Read section by section: Setup (install the stack with <code>jax-ai-stack[grain]</code>) ? define miniGPT with Flax
        ? <code>jax.sharding.Mesh</code> ? data loading and preprocessing ? loss and training step ? checkpoint saving.
        You must understand three key terms: <span class="t" data-tterm="Mesh" data-d="A multidimensional array of devices, with a name for each axis (such as batch / model). It describes which compute resources exist and how they are arranged.">Mesh</span>,
        <span class="t" data-tterm="PartitionSpec" data-d="Describes how each dimension of a tensor is distributed across mesh axes; None means that dimension is not sharded (replicated).">PartitionSpec</span>,
        <span class="t" data-tterm="NamedSharding" data-d="A combination of (Mesh, PartitionSpec) that tells the compiler how to shard a particular tensor.">NamedSharding</span>
      </td>
      <td>E6</td>
    </tr>
    <tr>
      <td>"JAX for PyTorch users"</td>
      <td><a href="https://docs.jaxstack.ai/en/latest/JAX_for_PyTorch_users.html" target="_blank" rel="noopener">JAX_for_PyTorch_users.html</a></td>
      <td>The whole article. This is the official reference for filling in the "PyTorch / JAX comparison table" in appendix B</td>
      <td>E6</td>
    </tr>
    <tr>
      <td>"Porting a PyTorch model to JAX"</td>
      <td><a href="https://docs.jaxstack.ai/en/latest/JAX_porting_PyTorch_model.html" target="_blank" rel="noopener">JAX_porting_PyTorch_model.html</a></td>
      <td>The whole article. Refer to it while porting E3's PyTorch implementation layer by layer</td>
      <td>E6</td>
    </tr>
    <tr>
      <td>"Introduction to Data Loaders"</td>
      <td><a href="https://docs.jaxstack.ai/en/latest/data_loaders.html" target="_blank" rel="noopener">data_loaders.html</a></td>
      <td>Only the Grain section (there are also separate CPU / GPU subpages). Goal: understand the division of responsibilities between <code>DataSource</code> and <code>Sampler</code></td>
      <td>E6</td>
    </tr>
    <tr>
      <td><strong>Google Colab introductory notebook</strong></td>
      <td><a href="https://colab.research.google.com/notebooks/intro.ipynb" target="_blank" rel="noopener">notebooks/intro.ipynb</a></td>
      <td>Only two sections: switching runtime types, and persisting files and disks (<code>/content</code> disappears with the session)</td>
      <td>All experiments</td>
    </tr>
    <tr>
      <td>Open the miniGPT tutorial directly in Colab</td>
      <td><a href="https://colab.research.google.com/github/jax-ml/jax-ai-stack/blob/main/docs/source/JAX_for_LLM_pretraining.ipynb" target="_blank" rel="noopener">JAX_for_LLM_pretraining.ipynb on Colab</a></td>
      <td>Enter through the tutorial page's "Run in Google Colab" button. This is also the fastest way to check whether your local version matches the official one</td>
      <td>E6</td>
    </tr>
    <tr>
      <td>Kaggle (TPU v5e-8)</td>
      <td><a href="https://www.kaggle.com/" target="_blank" rel="noopener">kaggle.com</a></td>
      <td>Come here when you really want to run a <code>(4, 2)</code> mesh. Free-tier Colab has only a single-core TPU and cannot do SPMD</td>
      <td>E6 extension</td>
    </tr>
  </tbody>
</table>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The one-sentence truth about TPUs (worth remembering separately)</h4>
  <p>
    JAX AI Stack's miniGPT tutorial was written for <strong>TPU v5e-8</strong> (available on Kaggle's free tier),
    using 4-way data parallelism + 2-way tensor parallelism. But the tutorial also states: <strong>as of October 2025,
    free-tier Colab only offers TPU v5e-1, which can no longer support SPMD</strong>.
  </p>
  <p>
    This explains a very common failure: you copy the <code>(4, 2)</code> mesh from the official tutorial,
    and Colab immediately errors out. The right move is to change the mesh to <code>(1, 1)</code> rather than give up.
    You do not have to change a single line of model code; you just lose the parallel speedup. E6 in appendix B was adapted using this approach.
  </p>
</section>

<h3>6. Table 3 - A 12-week intensive reading schedule</h3>
<p>
  This table ties modules, core readings, and experiments together. Each week's output must be <strong>something you can put in application materials</strong>,
  rather than "finished reading a few pages." Aim for 6?8 hours each week.
</p>
<table class="tbl small">
  <thead><tr><th>Week</th><th>What to read (papers and tutorials)</th><th>Matching experiment</th><th>This week's output</th></tr></thead>
  <tbody>
    <tr><td><strong>1</strong></td><td>Modules 00?01; #001 Strang linear algebra, #011 Cover & Thomas information theory; LLM Course chapter 1</td><td><strong>E1</strong></td><td>Three perplexity curves and a log table for bigram ? neural bigram ? MLP</td></tr>
    <tr><td><strong>2</strong></td><td>Module 02; #005 Eckart-Young SVD, #151 Karpathy's "Neural Networks: Zero to Hero" (one lecture builds the minbpe tokenizer by hand); LLM Course chapter 6 (Tokenizers)</td><td><strong>E2</strong></td><td>A comparison table of how four tokenizers split "fertility rate," plus cost conversions</td></tr>
    <tr><td><strong>3</strong></td><td>Modules 03?04; #041 Vaswani's original Attention paper, #057 Su RoPE; LLM Course chapter 1</td><td><strong>E3</strong> (first half)</td><td>A working mini Transformer that converges on TinyStories</td></tr>
    <tr><td><strong>4</strong></td><td>Modules 04?05; #081 Kaplan and #082 Chinchilla scaling laws; JAX AI Stack "JAX for PyTorch users"</td><td><strong>E3</strong> (second half)</td><td>Exact agreement between hand-calculated and program-counted parameters; FLOPs and MFU estimates</td></tr>
    <tr><td><strong>5</strong></td><td>Module 06; #125 Megatron-LM tensor parallelism, #129 GSPMD; JAX miniGPT tutorial</td><td><strong>E6</strong></td><td>Single-device JAX miniGPT + an item-by-item PyTorch / JAX comparison table</td></tr>
    <tr><td><strong>6</strong></td><td>Module 07 (SFT section); #145 QLoRA paper; TRL Quickstart, SFT Trainer, PEFT integration</td><td><strong>E4</strong></td><td>LoRA adapter + trainable-parameter proportion + base-model comparison outputs</td></tr>
    <tr><td><strong>7</strong></td><td>Module 07 (alignment section); #101 DPO paper, #102 GRPO paper; TRL DPO Trainer</td><td><strong>E5</strong></td><td>Preference-pair dataset + margin curve + conclusions from a ? sweep</td></tr>
    <tr><td><strong>8</strong></td><td>Module 09 first half; #028 Wainwright high-dimensional statistics, #037 Francis Bach learning theory; LLM Course chapter 11</td><td><strong>E7</strong> (first pass)</td><td>Model-ladder table with grouped cross-validation + permutation-test p value</td></tr>
    <tr><td><strong>9</strong></td><td>Module 09 second half; #038 Gretton MMD two-sample test; review stratified sampling and multiple comparisons</td><td><strong>E7</strong> (second pass)</td><td>Selection-bias experiment with added noise features; finalized conclusion template</td></tr>
    <tr><td><strong>10</strong></td><td>Modules 08, 10; #130 FlashAttention, #134 vLLM PagedAttention; bitsandbytes documentation</td><td><strong>E8</strong></td><td>Quantization VRAM/speed comparison table + concurrency-throughput-latency curves</td></tr>
    <tr><td><strong>11</strong></td><td>Modules 11?13; #121 Hennessy & Patterson architecture; TRL Jobs page (if moving to the cloud)</td><td>? (organize E1?E8 logs)</td><td>Compute budget table and subscription-equivalent quota conversions</td></tr>
    <tr><td><strong>12</strong></td><td>Modules 14?16; review the whole appendix A glossary; #012 MacKay inference and learning algorithms</td><td>? (reproduce E7 and E8 once)</td><td>Research report + oral-defense script; all experiments reproducible with one click</td></tr>
  </tbody>
</table>
<p>
  <strong>Two weeks of flexibility</strong>: If you find in week 5 that the JAX version is taking too much time,
  drop the second E7 pass in week 9, and change week 12's reproduction to E7 only.
  <strong>The only thing you cannot drop is E7</strong>: it directly corresponds to Checkpoint 7 in your application project.
</p>

<h3>7. How to use public interviews and video resources</h3>
<p>
  Videos and interviews are not "untrustworthy"; <strong>the dimensions you can trust differ</strong>. Their most valuable parts are
  <em>engineering experience</em> and <em>order-of-magnitude intuition</em>; the parts that age fastest are <em>specific numbers</em> and <em>interface locations</em>.
  Treat these two kinds of content separately, and you can absorb the experience without being misled.
</p>
<table class="tbl small">
  <thead><tr><th>Content type</th><th>Reliability</th><th>Why</th><th>How to use it</th></tr></thead>
  <tbody>
    <tr>
      <td>Reproducible engineering experience ("This setup lets me train 7B on 16GB")</td>
      <td><strong>High</strong></td>
      <td>It has a clear success criterion, and you can verify it within half an hour</td>
      <td>Copy the configuration, run it yourself, and record the result in your experiment ledger</td>
    </tr>
    <tr>
      <td>Order-of-magnitude estimates ("4-bit 7B weights take about 4GB")</td>
      <td><strong>High</strong></td>
      <td>Bit width and parameter count determine it, so it is physically hard to get wrong</td>
      <td>Use it as a mental-arithmetic check against your formula-based estimate</td>
    </tr>
    <tr>
      <td>Lessons from failures and pitfalls ("It blows up if you do not set the pad token")</td>
      <td><strong>High</strong></td>
      <td>The error is reproducible and often closer to real error messages than documentation is</td>
      <td>Turn it into your own troubleshooting checklist (the "common errors" in each appendix B section are this kind of content)</td>
    </tr>
    <tr>
      <td>Architecture and intuitive explanations ("Attention is like retrieval")</td>
      <td><strong>Medium</strong></td>
      <td>Analogies help you get started, but hide boundary conditions</td>
      <td>Use it as an entry point, then calibrate it with formulas and code</td>
    </tr>
    <tr>
      <td>Exact prices, rates, and quota multipliers</td>
      <td><strong>Low</strong></td>
      <td>Prices and quotas can change every month; the video's timestamp does not change with them</td>
      <td>Take only the "order of magnitude" (tens of times, a few dollars); check official pricing pages for exact numbers</td>
    </tr>
    <tr>
      <td>Interpretations of platform policies and terms</td>
      <td><strong>Low</strong></td>
      <td>The speaker often has not read the original text, or has read an old version</td>
      <td>Read the original ToS / Usage Policy; leave judgments such as "can this handle production traffic?" to the terms</td>
    </tr>
    <tr>
      <td>Interface instructions ("Click the third button at the top right")</td>
      <td><strong>Low</strong></td>
      <td>The steps stop working as soon as the UI changes, while the video stays unchanged</td>
      <td>Use it for a rough idea of where things are; follow the current interface when actually using it</td>
    </tr>
    <tr>
      <td>Leaderboards and claims such as "this model can reason / act autonomously"</td>
      <td><strong>Low</strong></td>
      <td>Data contamination, selective reporting, and marketing incentives exist</td>
      <td>For a conclusion, run your own minimal evaluation (the methodology in module 09)</td>
    </tr>
    <tr>
      <td>Business judgments and personal choices in interviews</td>
      <td><strong>It depends</strong></td>
      <td>The speaker has incentives (selling courses, tools, or viewpoints), and survivorship bias is present</td>
      <td>Ask three questions: What is their objective function? What is the sample size? Where are the counterexamples?</td>
    </tr>
  </tbody>
</table>

<section class="blk blk-warn">
  <h4><span class="ic">!</span>Three-step verification (within 30 minutes)</h4>
  <ol>
    <li><strong>Find official documentation</strong>: check library documentation for library parameters, platform documentation for platform behavior, and the original terms for rules.
        Only accept claims <strong>that can provide a link</strong>, including claims you write in your own notes.</li>
    <li><strong>Read the terms and pricing pages</strong>: any conclusion involving money, quotas, or "can I use it this way?"
        must be grounded in a ToS, Usage Policy, or Pricing page. <strong>Record the lookup date while you are there</strong>,
        because this is the only way for your future self six months later to know "this is what it said at the time."</li>
    <li><strong>Run it yourself</strong>: write a 20-line minimal reproduction.
        One line, <code>jax.devices()</code>, answers "Does free-tier Colab have an 8-core TPU?";
        one line, <code>torch.cuda.max_memory_allocated()</code>, answers "How much VRAM does 4-bit really save?"
        <strong>Do not spend two hours watching videos about something you can verify in one line.</strong></li>
  </ol>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Build your own research-source ledger</h4>
  <p>Maintain a <code>notes/resources.md</code> in your repository, with at least four fields in each entry:</p>
  <table class="tbl small">
    <thead><tr><th>Field</th><th>Why it is required</th><th>Example</th></tr></thead>
    <tbody>
      <tr><td>Link</td><td>Secondhand memory is unreliable; links are traceable</td><td>TRL dpo_trainer page</td></tr>
      <tr><td>Access date</td><td>Documentation changes; the date is the only time anchor</td><td>2026-10-03</td></tr>
      <tr><td>One-sentence conclusion</td><td>This is the only sentence you will read six months later</td><td>beta defaults to 0.1; smaller means more aggressive</td></tr>
      <tr><td>Verification status</td><td>Distinguishes "the docs say" from "I ran it"</td><td>Verified with E5</td></tr>
    </tbody>
  </table>
  <p>
    The value of this ledger increases monotonically over time: it permanently frees you from "searching for the same thing again,"
    while also demonstrating your ability to manage information.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test ? 1</div>
  <p class="q">You need to confirm the default value and exact meaning of DPO's <code>beta</code> parameter in TRL. Where should you check first?</p>
  <ul class="opts">
    <li>Search a video platform for "how to tune DPO beta" and watch the most-viewed video</li>
    <li>Ask "what is DPO's default beta?" in a chat window</li>
    <li data-ok>The DPO Trainer page in TRL's documentation (cross-checking the original DPO paper in Paper Index if needed), then pin down the version with <code>pip show trl</code></li>
    <li>Pick any DPO model README on the Hub</li>
  </ul>
  <p class="why">
    Parameter defaults are <strong>versioned facts</strong>. Documentation is the only authority, and it must match your actual version.
    That is exactly why you run <code>pip show trl</code> first. Videos and READMEs may both be out of date;
    a chat assistant's answer cannot give a verifiable version boundary (it may mix defaults from different versions).
    For one more layer of certainty: run <code>print(DPOConfig().beta)</code> in your notebook and get the truth in one line.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test ? 2</div>
  <p class="q">A video says, "Free-tier Colab TPUs now have 8 cores; just set the mesh to (4, 2) as in the official tutorial." What is the most reliable approach?</p>
  <ul class="opts">
    <li>Follow it, because that is what the official tutorial says</li>
    <li data-ok>First run <code>jax.devices()</code> to check the actual device count. The official tutorial itself says the free tier has only a single-core TPU v5e-1 and cannot support SPMD, so change the mesh to (1, 1); for 8 cores, use Kaggle's TPU v5e-8</li>
    <li>Give up on JAX immediately and switch to PyTorch</li>
    <li>Try changing <code>(4, 2)</code> to <code>(2, 4)</code></li>
  </ul>
  <p class="why">
    This is a question <strong>you can verify with one line of code</strong>: the output of <code>jax.devices()</code> is the only fact.
    Also note that the official tutorial already explicitly states this limit ("as of October 2025, free-tier Colab only offers TPU v5e-1, which can no longer support SPMD"), so the correct information was in the documentation all along.
    The video simply compressed it into one sentence and removed the date. Changing the axis order to <code>(2, 4)</code> will not create a second device.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test ? 3</div>
  <p class="q">You want to know "how to configure a multi-GPU training run on Hugging Face Jobs and roughly what it costs." Which set of pages should you check?</p>
  <ul class="opts">
    <li>TRL's SFT Trainer page + LLM Course chapter 11</li>
    <li>A price quote mentioned in an interview + experience from forum posts</li>
    <li data-ok>The Jobs page in the Hub documentation (configuration and hardware options) + the official pricing page (pricing basis), recording the lookup date</li>
    <li>vLLM documentation + bitsandbytes documentation</li>
  </ul>
  <p class="why">
    There are two independent sources of facts here: <strong>how to use the feature</strong> is in the Hub's Jobs documentation,
    and <strong>how much it costs</strong> is on the pricing page. Any conclusion about "price" must carry a date, because this information ages fastest.
    TRL's SFT Trainer page covers trainer parameters and data formats, not platform billing;
    vLLM and bitsandbytes handle the inference engine and quantization respectively, and have nothing to do with Jobs configuration.
    Remember this division: <em>check library documentation for library features, platform documentation for platform behavior and prices, and the original ToS for terms.</em>
  </p>
</div>
`

});
