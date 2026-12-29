# Use a Zotero collection in Research

1. Open Zotero on the same computer as the Loopomi backend. Under **Settings → Advanced**, enable communication with other applications on this computer.
2. In Loopomi, choose **Research → Browse Zotero** or **Tools → More tools → Zotero**. Choose **Load collections**, then **Read collection**. Use **Load more** for additional entries.
3. Choose **Open in Research** for a paper. The search field now contains its arXiv identifier. No public search or agent review has started.
4. Check the ID, then choose **Look up** to send that ID to arXiv or the Hugging Face Papers fallback. Review the public record before saving it to the [research library](research.md).

Loopomi reads one page of up to 50 collections or top-level items per request through the [Zotero desktop API](https://www.zotero.org/support/dev/web_api/v3/local_api) on `127.0.0.1:23119`. This is the personal library visible to the local Zotero desktop instance. The local API allows unauthenticated reads when enabled. Keep it on loopback and disable it in Zotero when no longer needed.

The reader recognizes modern arXiv links, archive identifiers and arXiv DOIs in the form `10.48550/arXiv.2203.11171`. Unsupported items, conflicting IDs and duplicate references on a page are omitted. Only a title and supported ID appear in the paper picker. Notes, attachments, annotations, abstracts and other private fields stay out of Research. Loopomi does not modify Zotero.

For scripts, `zotero_library(approved=True)` lists collections. Supply the selected key as `collection` to read [top-level items](https://www.zotero.org/support/dev/web_api/v3/basics). Use the returned `next` offset as `start` for another approved request. A null offset indicates the last page.
