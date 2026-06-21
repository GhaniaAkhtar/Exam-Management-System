import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import random
import warnings
warnings.filterwarnings('ignore')

DOMAINS = ['Computer Science', 'Artificial Intelligence', 'Business Analytics', 'Software Engineering', 'Electrical Engineering']
BATCHES = [19, 20, 21, 22, 23]

STUDENT_DATA_RAW = {
    19: {'Computer Science': 120, 'Artificial Intelligence': 90, 'Business Analytics': 70, 'Software Engineering': 110, 'Electrical Engineering': 100},
    20: {'Computer Science': 130, 'Artificial Intelligence': 95, 'Business Analytics': 75, 'Software Engineering': 115, 'Electrical Engineering': 105},
    21: {'Computer Science': 125, 'Artificial Intelligence': 100, 'Business Analytics': 80, 'Software Engineering': 120, 'Electrical Engineering': 110},
    22: {'Computer Science': 115, 'Artificial Intelligence': 88, 'Business Analytics': 72, 'Software Engineering': 108, 'Electrical Engineering': 98},
    23: {'Computer Science': 110, 'Artificial Intelligence': 85, 'Business Analytics': 68, 'Software Engineering': 105, 'Electrical Engineering': 95},
}

FACULTY_DATA = {
    'Computer Science':        ['Dr. Ahmed', 'Prof. Raza', 'Ms. Fatima', 'Mr. Bilal'],
    'Artificial Intelligence': ['Dr. Khan', 'Prof. Sara', 'Mr. Usman', 'Ms. Aisha'],
    'Business Analytics':      ['Dr. Malik', 'Prof. Nadia', 'Mr. Hamza'],
    'Software Engineering':    ['Dr. Ali', 'Prof. Zara', 'Mr. Tariq', 'Ms. Hina'],
    'Electrical Engineering':  ['Dr. Hassan', 'Prof. Iqbal', 'Ms. Sana', 'Mr. Faisal'],
}

ROOMS = []
for i in range(1, 26):
    ROOMS.append({'room_id': f'R{i:02d}', 'capacity': random.choice([30, 32, 35])})
for i in range(26, 31):
    ROOMS.append({'room_id': f'R{i:02d}', 'capacity': 25})


def build_student_dataframe():
    records = []
    student_id = 1
    for batch in BATCHES:
        for domain in DOMAINS:
            count = STUDENT_DATA_RAW[batch][domain]
            for _ in range(count):
                records.append({
                    'student_id': f'S{student_id:05d}',
                    'batch': batch,
                    'domain': domain,
                    'domain_code': DOMAINS.index(domain),
                    'batch_normalized': batch - 19
                })
                student_id += 1
    return pd.DataFrame(records)


def preprocess_for_clustering(df):
    feature_df = df[['domain_code', 'batch_normalized']].copy()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(feature_df)
    return scaled, scaler


def run_kmeans(scaled_features, n_clusters=25):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
    labels = kmeans.fit_predict(scaled_features)
    return labels, kmeans


def generate_seating_plan(df):
    rooms_df = pd.DataFrame(ROOMS)
    seating_records = []
    room_usage = {r['room_id']: 0 for r in ROOMS}

    for cluster_id in sorted(df['cluster'].unique()):
        cluster_students = df[df['cluster'] == cluster_id].copy()
        students_list = cluster_students['student_id'].tolist()
        idx = 0
        while idx < len(students_list):
            assigned = False
            for room in ROOMS:
                rid = room['room_id']
                seats_left = room['capacity'] - room_usage[rid]
                if seats_left > 0:
                    batch_take = min(seats_left, len(students_list) - idx)
                    for k in range(batch_take):
                        sid = students_list[idx + k]
                        row_info = df[df['student_id'] == sid].iloc[0]
                        seating_records.append({
                            'room_id': rid,
                            'student_id': sid,
                            'batch': row_info['batch'],
                            'domain': row_info['domain'],
                            'cluster': cluster_id,
                            'seat_number': room_usage[rid] + k + 1
                        })
                    room_usage[rid] += batch_take
                    idx += batch_take
                    assigned = True
                    break
            if not assigned:
                break

    return pd.DataFrame(seating_records)


def allocate_faculty(seating_df):
    faculty_records = []
    faculty_usage = {name: 0 for domain_list in FACULTY_DATA.values() for name in domain_list}

    for rid in seating_df['room_id'].unique():
        room_students = seating_df[seating_df['room_id'] == rid]
        domains_in_room = room_students['domain'].unique().tolist()

        assigned_faculty = []
        for domain in domains_in_room:
            available = FACULTY_DATA[domain]
            least_busy = min(available, key=lambda f: faculty_usage[f])
            if least_busy not in assigned_faculty:
                assigned_faculty.append(least_busy)
                faculty_usage[least_busy] += 1

        faculty_records.append({
            'room_id': rid,
            'assigned_faculty': ', '.join(assigned_faculty),
            'domains_covered': ', '.join(domains_in_room),
            'total_students': len(room_students)
        })

    return pd.DataFrame(faculty_records)


def generate_report(df_students, seating_df, faculty_df):
    lines = []
    lines.append("=" * 70)
    lines.append("       EXAM MANAGEMENT SYSTEM - FULL REPORT")
    lines.append("=" * 70)
    lines.append(f"\nTotal Students: {len(df_students)}")
    lines.append(f"Total Rooms Used: {seating_df['room_id'].nunique()}")
    lines.append(f"Total Clusters Formed: {df_students['cluster'].nunique()}")

    lines.append("\n--- STUDENT DISTRIBUTION BY DOMAIN & BATCH ---")
    pivot = df_students.groupby(['domain', 'batch']).size().unstack(fill_value=0)
    lines.append(pivot.to_string())

    lines.append("\n--- CLUSTER SUMMARY ---")
    cluster_summary = df_students.groupby('cluster').agg(
        total=('student_id', 'count'),
        domains=('domain', lambda x: ', '.join(sorted(x.unique())))
    ).reset_index()
    for _, row in cluster_summary.iterrows():
        lines.append(f"  Cluster {row['cluster']:2d}: {row['total']:4d} students | Domains: {row['domains']}")

    lines.append("\n--- SEATING PLAN (per room) ---")
    for rid in sorted(seating_df['room_id'].unique()):
        room_data = seating_df[seating_df['room_id'] == rid]
        room_cap = next(r['capacity'] for r in ROOMS if r['room_id'] == rid)
        fac_row = faculty_df[faculty_df['room_id'] == rid]
        fac_str = fac_row['assigned_faculty'].values[0] if len(fac_row) > 0 else 'N/A'
        lines.append(f"\n  Room {rid} (Capacity: {room_cap}, Seated: {len(room_data)})")
        lines.append(f"    Faculty: {fac_str}")
        batch_domain = room_data.groupby(['batch', 'domain']).size().reset_index(name='count')
        for _, bd in batch_domain.iterrows():
            lines.append(f"    Batch {bd['batch']} | {bd['domain']}: {bd['count']} students")

    lines.append("\n--- FACULTY ALLOCATION SUMMARY ---")
    for _, row in faculty_df.iterrows():
        lines.append(f"  {row['room_id']}: {row['assigned_faculty']} | Students: {row['total_students']}")

    lines.append("\n" + "=" * 70)
    return "\n".join(lines)


class ExamManagementApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Exam Management System - NUCES")
        self.root.geometry("1100x750")
        self.root.configure(bg="#1e1e2e")

        self.df_students = None
        self.seating_df = None
        self.faculty_df = None
        self.cluster_labels = None

        self.build_ui()

    def build_ui(self):
        title = tk.Label(self.root, text="Exam Management System", font=("Helvetica", 18, "bold"),
                         bg="#1e1e2e", fg="#cdd6f4")
        title.pack(pady=10)

        subtitle = tk.Label(self.root, text="NUCES Faisalabad-Chiniot Campus  |  K-Means Clustering Based",
                            font=("Helvetica", 10), bg="#1e1e2e", fg="#a6adc8")
        subtitle.pack()

        control_frame = tk.Frame(self.root, bg="#313244", padx=15, pady=15)
        control_frame.pack(fill='x', padx=20, pady=10)

        tk.Label(control_frame, text="Number of Clusters:", bg="#313244", fg="#cdd6f4",
                 font=("Helvetica", 10)).grid(row=0, column=0, padx=5, sticky='w')
        self.cluster_var = tk.IntVar(value=25)
        cluster_spin = ttk.Spinbox(control_frame, from_=5, to=50, textvariable=self.cluster_var, width=8)
        cluster_spin.grid(row=0, column=1, padx=5)

        tk.Label(control_frame, text="Filter Domain:", bg="#313244", fg="#cdd6f4",
                 font=("Helvetica", 10)).grid(row=0, column=2, padx=10, sticky='w')
        self.domain_filter = tk.StringVar(value="All")
        domain_combo = ttk.Combobox(control_frame, textvariable=self.domain_filter,
                                    values=["All"] + DOMAINS, width=22, state='readonly')
        domain_combo.grid(row=0, column=3, padx=5)

        tk.Label(control_frame, text="Filter Batch:", bg="#313244", fg="#cdd6f4",
                 font=("Helvetica", 10)).grid(row=0, column=4, padx=10, sticky='w')
        self.batch_filter = tk.StringVar(value="All")
        batch_combo = ttk.Combobox(control_frame, textvariable=self.batch_filter,
                                   values=["All"] + [str(b) for b in BATCHES], width=8, state='readonly')
        batch_combo.grid(row=0, column=5, padx=5)

        btn_frame = tk.Frame(self.root, bg="#1e1e2e")
        btn_frame.pack(pady=8)

        btn_style = {"font": ("Helvetica", 10, "bold"), "width": 18, "pady": 6, "cursor": "hand2", "bd": 0}

        tk.Button(btn_frame, text="Load & Cluster Data", bg="#89b4fa", fg="#1e1e2e",
                  command=self.load_and_cluster, **btn_style).grid(row=0, column=0, padx=8)
        tk.Button(btn_frame, text="Generate Seating Plan", bg="#a6e3a1", fg="#1e1e2e",
                  command=self.generate_seating, **btn_style).grid(row=0, column=1, padx=8)
        tk.Button(btn_frame, text="Allocate Faculty", bg="#fab387", fg="#1e1e2e",
                  command=self.allocate_fac, **btn_style).grid(row=0, column=2, padx=8)
        tk.Button(btn_frame, text="Generate Report", bg="#cba6f7", fg="#1e1e2e",
                  command=self.show_report, **btn_style).grid(row=0, column=3, padx=8)
        tk.Button(btn_frame, text="Clear All", bg="#f38ba8", fg="#1e1e2e",
                  command=self.clear_all, **btn_style).grid(row=0, column=4, padx=8)

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill='both', expand=True, padx=20, pady=5)

        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TNotebook", background="#1e1e2e", borderwidth=0)
        style.configure("TNotebook.Tab", background="#313244", foreground="#cdd6f4",
                        padding=[12, 5], font=("Helvetica", 9, "bold"))
        style.map("TNotebook.Tab", background=[("selected", "#89b4fa")], foreground=[("selected", "#1e1e2e")])

        self.tab_students = ttk.Frame(notebook)
        self.tab_seating = ttk.Frame(notebook)
        self.tab_faculty = ttk.Frame(notebook)
        self.tab_report = ttk.Frame(notebook)
        self.tab_stats = ttk.Frame(notebook)

        notebook.add(self.tab_students, text="Student Data")
        notebook.add(self.tab_seating, text="Seating Plan")
        notebook.add(self.tab_faculty, text="Faculty Allocation")
        notebook.add(self.tab_report, text="Full Report")
        notebook.add(self.tab_stats, text="Statistics")

        self.student_tree = self.make_treeview(self.tab_students,
            ['Student ID', 'Batch', 'Domain', 'Cluster'])

        self.seating_tree = self.make_treeview(self.tab_seating,
            ['Room', 'Student ID', 'Batch', 'Domain', 'Seat No.'])

        self.faculty_tree = self.make_treeview(self.tab_faculty,
            ['Room', 'Faculty Assigned', 'Domains Covered', 'Total Students'])

        self.report_text = scrolledtext.ScrolledText(self.tab_report, font=("Courier", 9),
                                                     bg="#1e1e2e", fg="#cdd6f4", wrap='word')
        self.report_text.pack(fill='both', expand=True, padx=5, pady=5)

        self.stats_text = scrolledtext.ScrolledText(self.tab_stats, font=("Courier", 9),
                                                    bg="#1e1e2e", fg="#a6e3a1", wrap='word')
        self.stats_text.pack(fill='both', expand=True, padx=5, pady=5)

        self.status_var = tk.StringVar(value="Ready. Click 'Load & Cluster Data' to begin.")
        status_bar = tk.Label(self.root, textvariable=self.status_var, bg="#313244", fg="#a6adc8",
                              font=("Helvetica", 9), anchor='w', padx=10)
        status_bar.pack(fill='x', side='bottom')

    def make_treeview(self, parent, columns):
        frame = tk.Frame(parent, bg="#1e1e2e")
        frame.pack(fill='both', expand=True, padx=5, pady=5)

        style = ttk.Style()
        style.configure("Custom.Treeview", background="#1e1e2e", foreground="#cdd6f4",
                        fieldbackground="#1e1e2e", rowheight=22, font=("Helvetica", 9))
        style.configure("Custom.Treeview.Heading", background="#313244", foreground="#89b4fa",
                        font=("Helvetica", 9, "bold"))
        style.map("Custom.Treeview", background=[("selected", "#313244")])

        tree = ttk.Treeview(frame, columns=columns, show='headings', style="Custom.Treeview")
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=180, anchor='center')

        vsb = ttk.Scrollbar(frame, orient='vertical', command=tree.yview)
        hsb = ttk.Scrollbar(frame, orient='horizontal', command=tree.xview)
        tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        tree.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')
        hsb.grid(row=1, column=0, sticky='ew')
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(0, weight=1)

        return tree

    def load_and_cluster(self):
        self.status_var.set("Building student dataset...")
        self.root.update()

        self.df_students = build_student_dataframe()
        scaled, _ = preprocess_for_clustering(self.df_students)

        n_clusters = self.cluster_var.get()
        self.status_var.set(f"Running K-Means with {n_clusters} clusters...")
        self.root.update()

        labels, kmeans = run_kmeans(scaled, n_clusters)
        self.df_students['cluster'] = labels

        for row in self.student_tree.get_children():
            self.student_tree.delete(row)

        display_df = self.df_students
        domain_f = self.domain_filter.get()
        batch_f = self.batch_filter.get()
        if domain_f != "All":
            display_df = display_df[display_df['domain'] == domain_f]
        if batch_f != "All":
            display_df = display_df[display_df['batch'] == int(batch_f)]

        for _, row in display_df.head(500).iterrows():
            self.student_tree.insert('', 'end', values=(
                row['student_id'], row['batch'], row['domain'], row['cluster']
            ))

        self.update_stats()
        self.status_var.set(f"Done. {len(self.df_students)} students loaded, {n_clusters} clusters formed. Showing first 500 rows.")

    def generate_seating(self):
        if self.df_students is None:
            messagebox.showwarning("Warning", "Please load and cluster data first.")
            return

        self.status_var.set("Generating seating plan...")
        self.root.update()

        self.seating_df = generate_seating_plan(self.df_students)

        for row in self.seating_tree.get_children():
            self.seating_tree.delete(row)

        for _, row in self.seating_df.head(1000).iterrows():
            self.seating_tree.insert('', 'end', values=(
                row['room_id'], row['student_id'], row['batch'], row['domain'], row['seat_number']
            ))

        self.status_var.set(f"Seating plan generated. {len(self.seating_df)} students seated across {self.seating_df['room_id'].nunique()} rooms.")

    def allocate_fac(self):
        if self.seating_df is None:
            messagebox.showwarning("Warning", "Please generate seating plan first.")
            return

        self.status_var.set("Allocating faculty members...")
        self.root.update()

        self.faculty_df = allocate_faculty(self.seating_df)

        for row in self.faculty_tree.get_children():
            self.faculty_tree.delete(row)

        for _, row in self.faculty_df.iterrows():
            self.faculty_tree.insert('', 'end', values=(
                row['room_id'], row['assigned_faculty'], row['domains_covered'], row['total_students']
            ))

        self.status_var.set(f"Faculty allocated across {len(self.faculty_df)} rooms.")

    def show_report(self):
        if self.df_students is None or self.seating_df is None or self.faculty_df is None:
            messagebox.showwarning("Warning", "Please complete all steps first (Load → Seating → Faculty).")
            return

        self.status_var.set("Generating full report...")
        self.root.update()

        report = generate_report(self.df_students, self.seating_df, self.faculty_df)
        self.report_text.delete('1.0', tk.END)
        self.report_text.insert(tk.END, report)
        self.status_var.set("Report generated successfully.")

    def update_stats(self):
        if self.df_students is None:
            return

        lines = []
        lines.append("STUDENT STATISTICS\n" + "=" * 50)
        lines.append(f"Total Students: {len(self.df_students)}")
        lines.append(f"Clusters: {self.df_students['cluster'].nunique()}\n")

        lines.append("By Domain:")
        for dom in DOMAINS:
            count = len(self.df_students[self.df_students['domain'] == dom])
            lines.append(f"  {dom}: {count}")

        lines.append("\nBy Batch:")
        for b in BATCHES:
            count = len(self.df_students[self.df_students['batch'] == b])
            lines.append(f"  Batch {b}: {count}")

        lines.append("\nCluster Sizes (top 10):")
        cs = self.df_students['cluster'].value_counts().head(10)
        for cl, cnt in cs.items():
            lines.append(f"  Cluster {cl}: {cnt} students")

        lines.append("\nRoom Capacities:")
        for r in ROOMS:
            lines.append(f"  {r['room_id']}: {r['capacity']} seats")

        self.stats_text.delete('1.0', tk.END)
        self.stats_text.insert(tk.END, "\n".join(lines))

    def clear_all(self):
        self.df_students = None
        self.seating_df = None
        self.faculty_df = None
        for tree in [self.student_tree, self.seating_tree, self.faculty_tree]:
            for row in tree.get_children():
                tree.delete(row)
        self.report_text.delete('1.0', tk.END)
        self.stats_text.delete('1.0', tk.END)
        self.status_var.set("Cleared. Ready for new session.")


if __name__ == "__main__":
    root = tk.Tk()
    app = ExamManagementApp(root)
    root.mainloop()