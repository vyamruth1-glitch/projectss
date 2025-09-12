import networkx as nx
from pyvis.network import Network
import re

class KnowledgeGraphBuilder:
    def __init__(self):
        self.G = nx.Graph()

    def _extract_entities(self, text):
        # very simple noun/phrase extractor as placeholder (split on commas/and/for)
        if not text: return []
        parts = re.split(r'[\.,;\n]', text)
        parts = [p.strip() for p in parts if len(p.strip())>6]
        return parts[:10]

    def add_documents(self, docs):
        for d in docs:
            title = d.get('title') or d.get('url') or 'doc'
            self.G.add_node(title, label='paper', title=title)
            ents = self._extract_entities(d.get('abstract','') or d.get('summary',''))
            for e in ents:
                self.G.add_node(e, label='entity', title=e)
                self.G.add_edge(title, e)

    def visualize(self, height=600, width=800):
        net = Network(height=str(height), width=str(width), notebook=False)
        net.from_nx(self.G)
        net.set_options("""{\n  "nodes": {"font": {"size": 12}},\n  "edges": {"color": {"inherit": true}}\n}""")
        html = net.generate_html()
        return html
