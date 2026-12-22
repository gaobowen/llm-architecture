"""Random access to NVIDIA RULER's sorted, deduplicated adjective-noun pairs."""

from bisect import bisect_right


class Words:
    """Avoid a six-million-string sort in every NIAH generator process."""

    def __init__(self, adjs, nouns):
        self.nouns = sorted(set(nouns))
        self.groups = []
        self.ends = []
        end = 0
        prefixes = sorted({a + "-" for a in adjs})
        i = 0
        while i < len(prefixes):
            j = i + 1
            while j < len(prefixes) and prefixes[j].startswith(prefixes[i]):
                j += 1
            if j > i + 1:
                words = sorted({p + n for p in prefixes[i:j] for n in self.nouns})
                self.groups.append(("", words))
            else:
                self.groups.append((prefixes[i], self.nouns))
            i = j
        for _, words in self.groups:
            end += len(words)
            self.ends.append(end)

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, i):
        group = bisect_right(self.ends, i)
        prefix, words = self.groups[group]
        return prefix + words[i - (self.ends[group - 1] if group else 0)]
