# Paper limitations

```latex
\paragraph{Generalization to unseen models.}
Our main results concern a fixed pool of candidate LLMs. In an
exploratory evaluation at $\lambda=0.5$, we expanded the pool from six
known LLMs to nine candidates across three held-out model folds.
Providing eight support queries left Lite's routing decisions unchanged
relative to zero support with the expanded pool. At eight support queries,
mean reward was $0.3902$ with nine candidates and $0.3987$ when the same
router was restricted to the six known models. Whether Lite can reliably
benefit from new models with limited support remains open.
```

[Balanced adaptation audit](rq2-balanced-adaptation-audit.md)
