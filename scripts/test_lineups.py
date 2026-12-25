import unittest
import lineups as l

class EvidenceTest(unittest.TestCase):
    def test_team_alias_and_names(self):
        self.assertEqual(l.club('Mönchengladbach'),l.club('Mönchengladbach'))
        self.assertEqual(l.club('Brighton & Hove Albion'),l.club('Brighton'))
        self.assertNotEqual(l.club('Paris FC'),l.club('PSG'))
        self.assertIsNotNone(l.match_name('Mateo Joseph',[{'name':'Mateo Joseph Fernández-Regatillo'}]))
        self.assertIsNone(l.match_name('J. Silva',[{'name':'João Silva'},{'name':'José Silva'}]))
        self.assertIsNotNone(l.match_player({'name':'Alysson Edward','shirt':'7'},[{'name':'Alysson','shirt':'7'}]))
        self.assertIsNone(l.match_player({'name':'Alysson Edward','shirt':'7'},[{'name':'Alysson','shirt':'9'}]))
    def test_lineups_status(self):
        stars=[{'name':f'Player {x}'} for x in range(11)]
        def line(mode,s=stars):return {'mode':mode,'starters':s}
        self.assertEqual(l.reconcile_lineups(line('predicted'),line('unknown',[]))[0],'predicted')
        self.assertEqual(l.reconcile_lineups(line('predicted'),line('published'))[0],'confirmed_1')
        self.assertEqual(l.reconcile_lineups(line('published'),line('published',stars[::-1]))[0],'confirmed_2')
        self.assertEqual(l.reconcile_lineups(line('published'),line('published',stars[:-1]+[{'name':'Different player'}]))[0],'conflict')
    def test_loss_confirmation(self):
        a={'name':'Victor Lindelöf','type':'injury','source':'FotMob'}
        b={'name':'Victor Nilsson Lindelöf','type':'injury','source':'FPL'}
        self.assertEqual(l.combine_losses([[a]],[])[0]['status'],'single_source')
        self.assertEqual(l.combine_losses([[a],[a]],[])[0]['status'],'single_source')
        self.assertEqual(l.combine_losses([[a],[b]],[])[0]['status'],'confirmed_2')
        self.assertEqual(l.combine_losses([[a],[{**b,'type':'doubtful'}]],[])[0]['status'],'conflict')
        self.assertEqual(l.combine_losses([[a]],[{'name':'Victor Lindelöf'}])[0]['status'],'conflict')
        self.assertEqual(l.combine_losses([[a]],[],[{'name':'Victor Lindelöf'}])[0]['status'],'conflict')
        self.assertEqual(l.role(900,16,12),'core')
        self.assertEqual(l.role(500,16,6),'rotation')
        self.assertEqual(l.role(None,16),'unknown')

if __name__=='__main__':unittest.main()
