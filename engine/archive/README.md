# Archived scripts

Nothing in the current pipeline imports these. They are kept to show how older results were made.

Do not publish anything from them without redoing the work:

- The desk builders contain numbers typed by hand (rank %, line pitch, row correlation), not measured.
- Several call the eBL API directly, with parallel workers, and read a failed lookup as "no joins".
  Use `engine/ebl_client.py` instead.
